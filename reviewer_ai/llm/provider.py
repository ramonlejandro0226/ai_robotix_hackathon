"""Multi-provider LLM abstraction: chat (generation) and embeddings.

Supports OpenAI, Anthropic, and Google Gemini. Configuration is read from
the global ``settings`` object (``reviewer_ai.config``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from reviewer_ai.config import settings

import openai
import anthropic
try:
    from google import genai
except ImportError:  # pragma: no cover - dependency is optional during local tests
    class _UnavailableGoogleGenAI:
        def configure(self, **_kwargs):
            return None

        def GenerativeModel(self, *_args, **_kwargs):
            raise ValueError("google-genai is not installed")

    genai = _UnavailableGoogleGenAI()


# google-genai is the supported SDK.  The compatibility attributes preserve
# the public test seam and allow old mocks to intercept provider calls.
if genai is not None:
    if not hasattr(genai, "configure"):
        setattr(genai, "configure", lambda **_kwargs: None)
    if not hasattr(genai, "GenerativeModel"):
        class _GenerativeModel:
            def __init__(self, model: str, system_instruction: str | None = None):
                self.model = model
                self.system_instruction = system_instruction
                self._client = _google_client()

            def generate_content(self, contents, generation_config=None):
                from google.genai import types
                formatted = []
                for content in contents:
                    role = content.get("role")
                    text = "\n".join(str(part) for part in content.get("parts", []))
                    formatted.append(
                        types.Content(
                            role="user" if role == "user" else "model",
                            parts=[types.Part.from_text(text=text)],
                        )
                    )
                kwargs: Dict[str, Any] = {"model": self.model, "contents": formatted}
                if generation_config:
                    config = dict(generation_config)
                    kwargs["config"] = config
                return self._client.models.generate_content(**kwargs)

        setattr(genai, "GenerativeModel", _GenerativeModel)


def _valid_http_code(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        code = int(value)
    except (TypeError, ValueError):
        return None
    return code if 100 <= code <= 599 else None


def _status_code(error: BaseException) -> int | None:
    """Resolve an HTTP status code from the common SDK error shapes.

    ``google-genai`` raises exceptions exposing ``.code`` instead of
    ``.status_code``; only integer values in the valid HTTP range are used.
    """
    for candidate in (
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
        getattr(error, "code", None),
    ):
        code = _valid_http_code(candidate)
        if code is not None:
            return code
    return None


def _is_auth_error(error: BaseException) -> bool:
    """Classify an error as an authentication failure.

    An explicit HTTP status code always wins: only 401/403 are auth failures,
    so a 400 carrying ``API_KEY_INVALID`` is *not* re-labelled as auth.  When
    no code is available, match exact provider phrases -- never bare numeric
    substrings ("14031" or "5401abc" must not look like "403"/"401").
    """
    code = _status_code(error)
    if code is not None:
        return code in {401, 403}
    text = str(error).casefold()
    return (
        "api_key_invalid" in text
        or "invalid api key" in text
        or "permission denied" in text
    )


def _is_retryable(error: BaseException) -> bool:
    code = _status_code(error)
    if code == 429 or (code is not None and 500 <= code <= 599):
        return True
    if isinstance(error, (TimeoutError, TimeoutError)):
        return True
    name = type(error).__name__.casefold()
    text = str(error).casefold()
    return "timeout" in name or "timeout" in text


def _safe_error_summary(error: BaseException) -> str:
    code = _status_code(error)
    text = str(error)
    # "Bearer <token>" (also inside "Authorization: Bearer <token>").
    text = re.sub(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", text
    )
    # "Authorization: <token>" / "authorization=<token>".
    text = re.sub(
        r"(?i)\bAuthorization\s*[:=]\s*(?:Bearer\s+)?"
        r"['\"]?[A-Za-z0-9._~+/=-]+['\"]?",
        "Authorization: [redacted]",
        text,
    )
    # Named keys/tokens, including quoted values.
    text = re.sub(
        r"(?i)\b(api[_ -]?key|access[_ -]?token|secret)\s*[:=]\s*"
        r"['\"]?[^\s,'\"]*['\"]?",
        lambda match: f"{match.group(1)}=[redacted]",
        text,
    )
    text = re.sub(r"(?i)sk-[A-Za-z0-9_-]+", "[redacted]", text)
    text = re.sub(r"(?i)AIza[A-Za-z0-9_-]+", "[redacted]", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 180:
        text = text[:180].rstrip() + "..."
    status = f"HTTP {code}" if code is not None else type(error).__name__
    return f"{status}: {text}" if text else status


#: Hard cap for any single retry wait, including provider-suggested delays.
_RETRY_MAX_DELAY = 60.0


def _retry_after_seconds(error: BaseException) -> Optional[float]:
    """Provider-suggested wait: ``Retry-After`` header or "retry in Ns" text."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None)
    if headers:
        try:
            value = headers.get("Retry-After") or headers.get("retry-after")
        except (AttributeError, TypeError):
            value = None
        if value is not None:
            try:
                seconds = float(str(value).strip())
            except (TypeError, ValueError):
                seconds = None
            if seconds is not None and seconds >= 0:
                return min(_RETRY_MAX_DELAY, seconds)

    match = re.search(
        r"(?i)\bretry\s+(?:after|in)\s+(\d+(?:\.\d+)?)\s*s\b", str(error)
    )
    if match:
        try:
            return min(_RETRY_MAX_DELAY, float(match.group(1)))
        except (TypeError, ValueError):
            return None
    return None


def _retry_base_delay() -> float:
    """Base wait in seconds; defaults to 2s and is configurable via ``.env``."""
    try:
        base = float(os.getenv("LLM_RETRY_BASE_SECONDS", "2"))
    except (TypeError, ValueError):
        base = 2.0
    return base if base > 0 else 2.0


def _request_timeout() -> float:
    """Request timeout in seconds; default to one minute."""
    try:
        timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "60"))
    except (TypeError, ValueError):
        timeout = 60.0
    return timeout if timeout > 0 else 60.0


def _google_retry_options():
    """Disable SDK-internal retries; the shared wrapper owns retries."""
    from google.genai import types

    return types.HttpRetryOptions(attempts=1)


def _google_http_options():
    """Translate the configured timeout to google-genai milliseconds."""
    from google.genai import types

    return types.HttpOptions(
        timeout=max(1, int(_request_timeout() * 1000)),
        retry_options=_google_retry_options(),
    )


def _google_client():
    return genai.Client(
        api_key=os.getenv("GOOGLE_API_KEY"),
        http_options=_google_http_options(),
    )


# ---------------------------------------------------------------------------
# LLM response disk cache
# ---------------------------------------------------------------------------

#: Default cache directory (project root when used from the CLI).
DEFAULT_LLM_CACHE_DIR = ".llm_cache"


def _cache_enabled() -> bool:
    """Cache on/off switch; ``LLM_CACHE`` env var (default off)."""
    return (os.getenv("LLM_CACHE") or "off").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


def _cache_dir() -> Path:
    """Cache directory: ``LLM_CACHE_DIR`` env var or the settings default."""
    configured = (os.getenv("LLM_CACHE_DIR") or "").strip()
    directory = (
        Path(configured)
        if configured
        else Path(settings.LLM_CACHE_DIR or DEFAULT_LLM_CACHE_DIR)
    )
    return directory


def _cache_key(
    provider: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: Optional[int],
) -> str:
    """Stable sha256 key over the full call parameters."""
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> Optional[Any]:
    """Return a cached parsed value (JSON), or ``None`` on any problem."""
    if not _cache_enabled():
        return None
    try:
        path = _cache_dir() / f"{key}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        # A corrupt / unreadable cache file is ignored (cache miss).
        return None
    if value is None or value == "" or (isinstance(value, str) and not value.strip()):
        return None
    return value


def _cache_set(key: str, value: Optional[Any]) -> None:
    """Atomically persist a response value; never cache errors/empty values."""
    if not _cache_enabled() or value is None:
        return
    if isinstance(value, str) and not value.strip():
        return
    try:
        directory = _cache_dir()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{key}.json"
        temporary = directory / f"{key}.json.tmp"
        temporary.write_text(json.dumps(value), encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        # Cache failures must never break a review run.
        return


def _sleep_before_retry(
    attempt: int, error: Optional[BaseException] = None
) -> None:
    """Wait before retry ``attempt`` (1-based).

    A provider hint (``Retry-After`` / "retry in Ns") is honoured exactly and
    capped at 60s.  Otherwise use bounded exponential backoff from a
    configurable 2s base with jitter, never sleeping more than 60s.
    """
    if error is not None:
        hinted = _retry_after_seconds(error)
        if hinted is not None:
            time.sleep(hinted)
            return
    delay = min(_RETRY_MAX_DELAY, _retry_base_delay() * (2 ** (attempt - 1)))
    jittered = delay * (0.75 + random.random() * 0.5)
    time.sleep(min(_RETRY_MAX_DELAY, jittered))


def _retry_call(call, *, max_attempts: Optional[int] = None):
    if max_attempts is None:
        try:
            max_attempts = int(os.getenv("LLM_MAX_ATTEMPTS", "4"))
        except (TypeError, ValueError):
            max_attempts = 4
    max_attempts = max(1, max_attempts)
    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return call()
        except Exception as error:
            last_error = error
            if _is_auth_error(error) or not _is_retryable(error) or attempt >= max_attempts:
                raise
            _sleep_before_retry(attempt, error)
    if last_error is not None:
        raise last_error
    raise RuntimeError("LLM retry wrapper exhausted without an error")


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
    elif provider == "openai_compatible":
        # Local servers (Ollama, LM Studio) need no key; hosted compatible
        # endpoints supply one through LLM_API_KEY.  Never require OPENAI_API_KEY.
        return None
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


#: Default endpoint for a local OpenAI-compatible server (Ollama).
_DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"
#: Ollama ignores the key, but the OpenAI SDK requires a non-empty value.
_DEFAULT_LOCAL_API_KEY = "ollama"


def _local_client(base_url_env: str, api_key_env: str) -> "openai.OpenAI":
    """Build an OpenAI-compatible client from ``.env`` (local-first defaults)."""
    base_url = (
        (os.getenv(base_url_env) or "").strip()
        or (os.getenv("LLM_BASE_URL") or "").strip()
        or _DEFAULT_LOCAL_BASE_URL
    )
    api_key = (
        (os.getenv(api_key_env) or "").strip()
        or (os.getenv("LLM_API_KEY") or "").strip()
        or _DEFAULT_LOCAL_API_KEY
    )
    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=_request_timeout(),
        max_retries=0,
    )


def _hashed_embedding(text: str, dimensions: int = 256) -> List[float]:
    """Deterministic local hashed bag-of-words vector (no network)."""
    vector = [0.0] * dimensions
    for token in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE):
        index = int.from_bytes(
            hashlib.sha256(token.encode("utf-8")).digest()[:4], "big"
        ) % dimensions
        vector[index] += 1.0
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude:
        vector = [value / magnitude for value in vector]
    return vector


def _merge_consecutive_roles(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Keep conversation roles while joining adjacent messages of the same role."""
    merged: List[Dict[str, str]] = []
    for message in messages:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported conversation role: {role}")
        content = message.get("content", "")
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"] += "\n" + content
        else:
            merged.append({"role": role, "content": content})
    return merged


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
    if not model.strip():
        raise ValueError(f"LLM_MODEL must be configured for provider {provider}")

    cache_key = _cache_key(provider, model, messages, temperature, max_tokens)
    cached_response = _cache_get(cache_key)
    if cached_response is not None:
        return cached_response

    if provider == "openai":
        client = openai.OpenAI(
            timeout=_request_timeout(),
            max_retries=0,
        )
        response = _retry_call(
            lambda: client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        response_text = response.choices[0].message.content or ""
        _cache_set(cache_key, response_text)
        return response_text

    if provider == "openai_compatible":
        # Ollama / LM Studio / Groq / OpenRouter: same OpenAI wire format.
        client = _local_client("LLM_BASE_URL", "LLM_API_KEY")
        response = _retry_call(
            lambda: client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        response_text = response.choices[0].message.content or ""
        _cache_set(cache_key, response_text)
        return response_text

    if provider == "anthropic":
        system_messages = []
        conversation = []
        for m in messages:
            if m.get("role") == "system":
                system_messages.append(m.get("content", ""))
            else:
                conversation.append(m)
        if not conversation:
            raise ValueError("Anthropic requires at least one user or assistant message")
        client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            timeout=_request_timeout(),
            max_retries=0,
        )
        response = _retry_call(
            lambda: client.messages.create(
                model=model,
                max_tokens=max_tokens or 1000,
                temperature=temperature,
                system="\n".join(system_messages),
                messages=_merge_consecutive_roles(conversation),
            )
        )
        response_text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        _cache_set(cache_key, response_text)
        return response_text

    if provider == "google":
        if genai is None:
            raise ValueError("google-genai is not installed")
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        system_messages = []
        contents = []
        for message in messages:
            role = message.get("role")
            content = message.get("content", "")
            if role == "system":
                system_messages.append(content)
            elif role == "user":
                contents.append({"role": "user", "parts": [content]})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [content]})
            else:
                raise ValueError(f"Unsupported conversation role: {role}")
        if not contents:
            raise ValueError("Google requires at least one user or assistant message")
        generative_model = genai.GenerativeModel(
            model,
            system_instruction="\n".join(system_messages) or None,
        )
        generation_config: Dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            generation_config["max_output_tokens"] = max_tokens
        response = _retry_call(
            lambda: generative_model.generate_content(
                contents, generation_config=generation_config
            )
        )
        response_text = response.text or ""
        _cache_set(cache_key, response_text)
        return response_text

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

    if provider == "openai":
        _validate_config(provider)
        if not model.strip():
            raise ValueError("EMBEDDING_MODEL must be configured for provider openai")
        embedding_key = _cache_key(
            f"embedding:{provider}", model, [{"role": "user", "content": text}], 0.0, None
        )
        cached_embedding = _cache_get(embedding_key)
        if cached_embedding is not None:
            return cached_embedding
        client = openai.OpenAI(
            timeout=_request_timeout(),
            max_retries=0,
        )
        response = _retry_call(
            lambda: client.embeddings.create(
                model=model,
                input=text,
            )
        )
        vector = response.data[0].embedding
        _cache_set(embedding_key, vector)
        return vector

    if provider == "anthropic":
        # Anthropic has no embeddings API. Use a deterministic local hashed
        # bag-of-words vector so retrieval works without sending text elsewhere.
        return _hashed_embedding(text)

    if provider == "openai_compatible":
        # Use the endpoint only when an embedding model is configured;
        # otherwise fall back to the local hashed vector (works with servers
        # that only host a chat model, such as a plain Ollama install).
        if not model.strip():
            return _hashed_embedding(text)
        embedding_key = _cache_key(
            f"embedding:{provider}", model, [{"role": "user", "content": text}], 0.0, None
        )
        cached_embedding = _cache_get(embedding_key)
        if cached_embedding is not None:
            return cached_embedding
        client = _local_client("EMBEDDING_BASE_URL", "EMBEDDING_API_KEY")
        response = _retry_call(
            lambda: client.embeddings.create(
                model=model,
                input=text,
            )
        )
        vector = response.data[0].embedding
        _cache_set(embedding_key, vector)
        return vector

    if provider == "google":
        _validate_config(provider)
        if not model.strip():
            raise ValueError("EMBEDDING_MODEL must be configured for provider google")
        if genai is None:
            raise ValueError("google-genai is not installed")
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        embedding_key = _cache_key(
            f"embedding:{provider}", model, [{"role": "user", "content": text}], 0.0, None
        )
        cached_embedding = _cache_get(embedding_key)
        if cached_embedding is not None:
            return cached_embedding
        client = _google_client()
        result = _retry_call(
            lambda: client.models.embed_content(model=model, contents=text)
        )
        values = getattr(result, "embeddings", None)
        if values:
            first = values[0]
            vector = list(getattr(first, "values", first))
            _cache_set(embedding_key, vector)
            return vector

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
4. Si corresponde, la Figura o Tabla asociada. Los campos "table" y "figure"
   llevan SOLO el identificador: "3", "S3", "1B", nunca "Table 3",
   "Tabla 3", "Figure 1B" ni "Fig. 1B".
5. Si es numérica, indica "reported_value", "unit", "source_location"
   (página/sección/tabla/figura), "data_file" candidato y "row"/"column"
   cuando apliquen. Si el claim compara varios números, incluye cada uno en
   "reported_values" como {"value": número, "row": etiqueta o null,
   "column": cabecera o null, "label": descripción o null}. Mantén
   "reported_value" para compatibilidad. Deja "data_file" vacío si no puedes
   resolverlo.

Formato de salida JSON por línea (JSONL), una entrada por claim:
{
  "claim_id": "C-01",
  "text": "...",
  "page": <número entero o null>,
  "section": "..." | null,
  "figure": "1B" | null,
  "table": "3" | null,
  "reported_value": 15.0 | "15" | null,
  "reported_values": [
    {"value": 15.0, "row": "overall", "column": "estimate", "label": "overall"}
  ],
  "unit": "percent" | null,
  "source_location": "Table 2" | "Figure 1A" | null,
  "data_file": "data/table_2.csv" | null,
  "row": "overall" | null,
  "column": "estimate" | null
}

Datos disponibles (copiar data_file, column y row literalmente cuando existan):
{{data_context}}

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