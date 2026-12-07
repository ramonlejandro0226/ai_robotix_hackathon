"""Multi-provider LLM abstraction: chat (generation) and embeddings.

Supports OpenAI, Anthropic, and Google Gemini. Configuration is read from
the global ``settings`` object (``reviewer_ai.config``).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import openai
import anthropic
import google.generativeai as genai


def _validate_config(provider: str) -> None:
    """Ensure the required API key is available for the chosen provider."""
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable not set")
    elif provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
    elif provider == "google":
        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("GOOGLE_API_KEY environment variable not set")
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


# ---------------------------------------------------------------------------
# Chat (generation) helpers
# ---------------------------------------------------------------------------

def chat_completion(
    provider: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
) -> str:
    """Call the LLM chat completion API and return the text response."""

    _validate_config(provider)

    if provider == "openai":
        response = openai.ChatCompletion.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    if provider == "anthropic":
        # Anthropic uses a different message format: system + user/assistant
        system_msg = ""
        user_msg = ""
        for m in messages:
            if m.get("role") == "system":
                system_msg = m.get("content", "")
            elif m.get("role") == "user":
                user_msg += m.get("content", "") + "\n"
            elif m.get("role") == "assistant":
                user_msg += m.get("content", "") + "\n"
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens or 1000,
            temperature=temperature,
            system=system_msg,
            messages=[{"role": "user", "content": user_msg}],
        )
        # Return the last assistant message content
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""

    if provider == "google":
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        model = genai.GenerativeModel(model)
        response = model.generate_content(messages[-1]["content"] if messages else "")
        return response.text or ""

    raise ValueError(f"Unsupported provider: {provider}")


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def get_embedding(
    provider: str,
    model: str,
    text: str,
) -> List[float]:
    """Return an embedding vector for the given text."""

    _validate_config(provider)

    if provider == "openai":
        response = openai.Embedding.create(
            model=model,
            input=text,
        )
        return response.data[0].embedding

    if provider == "anthropic":
        # Anthropic embeddings via API
        # Note: this is a placeholder; actual API may differ
        raise NotImplementedError("Anthropic embeddings not yet implemented in this demo")

    if provider == "google":
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        result = genai.embed_content(model=model, content=text)
        return result["embedding"]  # type: ignore

    raise ValueError(f"Embedding not supported for provider: {provider}")


# ---------------------------------------------------------------------------
# Prompt templates (kept here so they're provider-agnostic)
# ---------------------------------------------------------------------------

PROMPT_EXTRACT_CLAIMS = """\
Extraer las afirmaciones principales (claims) del siguiente artículo científico.

Para cada afirmación, indica:
1. El texto de la afirmación.
2. La página donde aparece.
3. La sección (Abstract, Introducción, Resultados, Conclusión, etc.).
4. Si corresponde, la Figura o Tabla asociada.

Formato de salida JSON por línea (JSONL), una entrada por claim:
{
  "claim_id": "C-01",
  "text": "...",
  "page": <número entero o null>,
  "section": "..." | null,
  "figure": "..." | null,
  "table": "..." | null
}

Artículo:
{{paper_text}}
"""

PROMPT_VERDICT = """\
Evaluar si la evidencia respalda la siguiente afirmación (claim) del artículo.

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
"""

PROMPT_SUMMARY = """\
Resumir los resultados de revisión de una colección de papers científicos.

Datos de entrada (JSON con todos los dossiers):
{{collection_data}}

Instrucciones:
- Proporcionar un resumen global por papel y uno agregado de toda la colección.
- Incluir métricas: total de papers, total de claims, % verified/failed/inconclusive/not_runnable.
- Identificar fallos o discrepancias comunes.
- Mantener trazabilidad: cada afirmación global debe citar al menos un paper fuente con el formato [paper_id | ...].

Resumen:
"""