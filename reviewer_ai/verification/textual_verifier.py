"""Verify claims against the paper's textual evidence using embeddings + LLM re-ranking.

For each claim, the system:
1. Retrieves relevant passages from the paper (by page/section/figure/table) using embeddings.
2. Asks the LLM to produce a verdict (verified / failed / inconclusive) with a citation.
"""

from __future__ import annotations

import json
from typing import List, Dict, Any

from reviewer_ai.core.models import Claim, Verdict, Evidence, Paper
from reviewer_ai.core.citations import parse_citation, format_citation, make_paper_citation
from reviewer_ai.llm.provider import chat_completion


def _build_evidence_context(paper: Paper, claim: Claim) -> str:
    """Build a context string of relevant text chunks for the given claim.

    In a full implementation, this would use embeddings + vector search.
    For now, we slide through the paper's full text and pick chunks near the
    claim's page/section.
    """
    # Simple heuristic: use the full paper text around the claimed page(s)
    page = claim.page
    section = claim.section

    # If we have specific page/section, try to extract a chunk
    if page and 1 <= page <= 100:  # arbitrary bounds check
        # We'll just include the page text; in production this would be vector-retrieved
        chunks = paper.raw_text.split("\n--- PAGE ")
        relevant_chunks = []
        for chunk in chunks:
            # crude check if this chunk mentions the section
            if section and section.lower() in chunk.lower():
                relevant_chunks.append(chunk)
        if relevant_chunks:
            return "\n".join(relevant_chunks[:5])  # top 5 matching chunks
        # fallback: just return the requested page
        if page <= len([c for c in chunks if c.strip()]):
            # find the page
            for i, c in enumerate(chunks):
                if f"--- PAGE {page} ---" in c:
                    return c
    # If we can't determine, return the full text (truncated)
    return paper.raw_text[:2000]


def verify_claims(
    paper: Paper,
    claims: List[Claim],
    llm_provider: str,
    llm_model: str,
) -> List[Verdict]:
    """Verify each claim against the paper and return a list of Verdict objects.

    Each Verdict includes status, confidence, evidence, and an exact citation.
    """
    verdicts: List[Verdict] = []

    for claim in claims:
        # Build evidence context
        evidence_context = _build_evidence_context(paper, claim)

        # Build the verdict prompt
        prompt = PROMPT_VERDICT.replace("{{claim_text}}", claim.text)\
            .replace("{{page}}", str(claim.page) if claim.page else "desconocido")\
            .replace("{{section}}", claim.section if claim.section else "desconocida")\
            .replace("{{evidence_text}}", evidence_context)

        messages = [
            {"role": "system", "content": "Evalúa si la evidencia respalda la afirmación. Responde SOLO con JSON."},
            {"role": "user", "content": prompt},
        ]

        try:
            response_text = chat_completion(llm_provider, llm_model, messages, temperature=0.0)
            verdict_data = json.loads(response_text.strip())
        except (json.JSONDecodeError, Exception) as e:
            # If LLM fails, mark as inconclusive
            verdict_data = {
                "status": "inconclusive",
                "confidence": 0.0,
                "evidence": f"Error al obtener veredicto del LLM: {e}",
                "citation": make_paper_citation(paper.paper_id),
            }

        # Extract or generate citation
        citation_str = verdict_data.get("citation", make_paper_citation(paper.paper_id))

        # Ensure citation format
        if not validate_citation_format(citation_str):
            # Try to fix it or use default
            citation_str = make_paper_citation(paper.paper_id)

        verdict = Verdict(
            status=verdict_data.get("status", "inconclusive"),
            confidence=float(verdict_data.get("confidence", 0.0)),
            evidence=Evidence(
                source=citation_str,
                text=verdict_data.get("evidence", ""),
                location="",
            ),
            citation=citation_str,
            notes=verdict_data.get("notes", ""),
        )
        verdicts.append(verdict)

    return verdicts


# Prompt template (kept local for this module)
PROMPT_VERDICT = """\"\"\"Evaluar si la evidencia respalda la siguiente afirmación (claim) del artículo.

Claim: {{claim_text}}
Ubicación: pág. {{page}}, sección {{section}}.

Evidencia disponible en el papel (extractos de texto, tablas, figuras):
{{evidence_text}}

Instrucciones:
- Responde SOLO con JSON.
- Campos obligatorios: "status" (verified / failed / inconclusive / not_runnable),
  "confidence" (0.0 - 1.0), "evidence" (texto justificatorio), "citation" (formato exacto:
  [paper_id | pág. X, sección Y, Figura/Tabla Z] o [paper_id | archivo:línea]).
- Si la afirmación no puede verificarse por falta de datos en el papel, usa "inconclusive".
- Si no se puede ejecutar el código asociado, usa "not_runnable" y explica por qué.

Respuesta JSON:
\"\"\"
"""