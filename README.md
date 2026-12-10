# AI Scientific Paper Reviewer

Revisor de colecciones de artículos científicos asistido por LLM. Extrae las
afirmaciones verificables de cada paper, las contrasta con el texto y con los
datos/código disponibles, y genera **dossiers trazables** (Markdown + JSON) y un
**resumen de colección**.

El principio central es la honestidad epistémica: **si no hay evidencia
verificable, el resultado es `Cannot be assessed`** y se registra la brecha. El
sistema nunca inventa citas, valores ni evidencia.

---

## Características

- **Trazabilidad obligatoria**: toda afirmación y veredicto lleva una cita en
  formato `[paper_id | pág. X, sección Y, Figura/Tabla Z]` o
  `[paper_id | archivo:línea]`.
- **Extracción tolerante**: acepta JSONL, arrays JSON y bloques de código
  cercados devueltos por el LLM (`parse_llm_json`); nunca lanza por una
  respuesta mal formada.
- **Cobertura completa por tandas**: extrae páginas completas del paper en
  llamadas acotadas, prioriza Resultados/Tablas/Figuras y deduplica claims con
  numeración global; los límites configurados generan brechas explícitas.
- **Verificación textual**: recuperación por páginas/secciones con embeddings y
  re-clasificación por LLM. Todo fragmento citado debe aparecer literalmente en
  la fuente extraída del PDF.
- **Verificación numérica determinista**: compara la celda indicada
  (`data_file`, `row`, `column`) con el valor reportado. El redondeo solo puede
  verificar valores con al menos dos decimales o dos cifras significativas;
  una coincidencia numérica exacta se admite aunque el valor tenga menos
  precisión. Los valores más imprecisos que coinciden únicamente al redondear
  quedan como `Cannot be assessed` con una brecha explícita. Los archivos se
  resuelven por ID de tabla/figura o contenido numérico; si hay empate, no se
  adivina. Los claims con varios valores solo se verifican cuando todos
  coinciden en la misma fila. Una columna arbitraria no produce `Verified`.
- **Sandbox de código**: ejecución en un directorio temporal aislado con timeout
  configurable; `.rda`/`.Rd` se marcan como `not_runnable` (no son errores).
- **Multi-proveedor**: OpenAI, Anthropic, Google y endpoints compatibles con la
  API de OpenAI (Ollama, LM Studio, Groq, OpenRouter).
- **Caché en disco opcional** de respuestas de chat y embeddings.
- **Claims manuales** con `--claims-file`, validados y marcados explícitamente
  como proporcionados por el usuario (no extraídos por el sistema).
- **Modo offline** sin llamadas a proveedores ni ejecución de scripts.
- **Salida dual**: Markdown legible + JSON estructurado y validado con Pydantic.

---

## Instalación

Requisitos: Python 3.10+ (el entorno de referencia usa 3.15.2).

```powershell
python -m pip install -r requirements.txt
```

Dependencias principales: `pymupdf`, `pdfplumber`, `pandas`, `openpyxl`,
`nbformat`, `pydantic`, `openai`, `anthropic`, `google-genai`, `pytest`.

`requirements-r.txt` contiene dependencias opcionales para soporte de R; no es
necesario instalarlo para revisar papers.

---

## Configuración

Copia la plantilla y edita los valores:

```powershell
copy .env.example .env
```

`.env` está ignorado por Git: **nunca subas claves al repositorio**.

| Variable | Descripción |
|----------|-------------|
| `LLM_PROVIDER` | `openai`, `anthropic`, `google` u `openai_compatible`. |
| `LLM_MODEL` | ID de modelo aceptado por el proveedor (obligatorio). |
| `LLM_BASE_URL` | Endpoint para `openai_compatible` (por defecto Ollama local). |
| `LLM_API_KEY` | Clave del endpoint compatible; Ollama la ignora. |
| `EMBEDDING_PROVIDER` | Proveedor de embeddings. |
| `EMBEDDING_MODEL` | Modelo de embeddings (obligatorio salvo fallback local). |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` | Claves de proveedor. |
| `LLM_MAX_ATTEMPTS` | Intentos por llamada ante 429/5xx/timeout. |
| `LLM_RETRY_BASE_SECONDS` | Base del backoff exponencial con jitter (tope 60 s). |
| `LLM_REQUEST_TIMEOUT` | Timeout por solicitud al SDK, en segundos (por defecto 60); los reintentos internos del SDK están desactivados y los controla el wrapper. |
| `LLM_CACHE` | `on`/`off` para la caché en disco. |
| `LLM_CACHE_DIR` | Carpeta de caché (por defecto `.llm_cache`, ignorada por Git). |
| `CLAIM_EXTRACT_BUDGET_CHARS` | Presupuesto de texto por tanda de extracción (por defecto 12000; reduce este valor si el proveedor limita tokens por solicitud). |
| `CLAIM_EXTRACT_MAX_CLAIMS` | Límite de claims por paper (por defecto 40); alcanzar el límite genera una brecha explícita. |
| `EVIDENCE_CONTEXT_MAX_CHARS` | Máximo de caracteres de evidencia por claim (por defecto 12000; cualquier recorte se registra). |
| `SANDBOX_TIMEOUT` | Timeout en segundos por ejecución de código. |

La CLI activa la caché por defecto; `--no-cache` la desactiva para esa ejecución.

---

## Uso

### Revisar una colección

```powershell
.\.venv\Scripts\python.exe reviewer_ai/cli/main.py review AI_Robotix_Hackathon_Papers --output outputs
```

### Modo offline (sin LLM ni ejecución de código)

Útil para validar la ingestión y el formato de salida:

```powershell
.\.venv\Scripts\python.exe reviewer_ai/cli/main.py review AI_Robotix_Hackathon_Papers --output outputs_offline --offline
```

En este modo los claims del LLM no se extraen ni se evalúan; el dossier lo
declara explícitamente.

### Demo reproducible sin modelo

Ejecuta la demo con cinco claims Meigs escritos a mano y verificación
determinista de datos:

```powershell
.\.venv\Scripts\python.exe reviewer_ai\cli\main.py review AI_Robotix_Hackathon_Papers --output outputs_demo --offline --claims-file claims_meigs.json
```

Para la demo sintética de discrepancia, copia el paper a `$env:TEMP`, cambia
`0.581` por `0.612` únicamente en la fila `Sex` de la copia y ejecuta:

```powershell
.\.venv\Scripts\python.exe reviewer_ai\cli\main.py review $tempRoot --output outputs_demo_alterado --offline --claims-file claims_meigs.json
```

`$tempRoot` debe apuntar a la carpeta temporal con la copia de Meigs. Los
comandos completos de preparación, modificación y limpieza están en
[`examples/README.md`](./examples/README.md). Estas demos no ejecutan extracción
por LLM ni verificación textual.

### Claims manuales

```powershell
.\.venv\Scripts\python.exe reviewer_ai/cli/main.py review AI_Robotix_Hackathon_Papers --output outputs --claims-file claims.json
```

Formato `claims.json` (clave = nombre de la carpeta del paper):

```json
{
  "01_Meigs_2008_Type_2_Diabetes": [
    {
      "claim_id": "C-01",
      "text": "The model discrimination c statistic with score was 0.581.",
      "page": 1,
      "section": "Results",
      "table": "Table 3",
      "reported_value": 0.581,
      "data_file": "data/table_3_model_discrimination.csv",
      "row": "Sex",
      "column": "c_statistic_with_score"
    }
  ]
}
```

- Los papers no listados usan la extracción normal por LLM.
- Las entradas inválidas se descartan con una brecha (`reporting_gap`), sin
  romper la ejecución.
- El dossier marca los claims como **proporcionados manualmente**.
- El texto del claim debe aparecer literalmente en el paper; si no, el veredicto
  positivo se degrada a `Cannot be assessed`.

### Desactivar la caché

```powershell
.\.venv\Scripts\python.exe reviewer_ai/cli/main.py review AI_Robotix_Hackathon_Papers --output outputs --no-cache
```

---

## Salidas

```
outputs/
├── dossiers/
│   ├── <paper_id>.md      # Dossier legible
│   └── <paper_id>.json    # Dossier estructurado (validado con Pydantic)
├── summary/
│   ├── collection_summary.md
│   └── collection_summary.json
└── logs/                  # Logs JSONL (si están habilitados)
```

Cada dossier incluye: resumen extractivo, claims numerados con su cita, estado
por claim (`Verified`, `Contradicted`, `Cannot be assessed`), evidencia literal,
brechas de reporte separadas de problemas documentados, preguntas para autores y
una recomendación determinista con su confianza. La confianza de claims no
evaluables se muestra como `n/a` (JSON `null`).

---

## Estados de veredicto

| Estado | Significado |
|--------|-------------|
| `Verified` | La evidencia extraída respalda el claim (texto literal o celda de datos coincidente). |
| `Contradicted` | La evidencia o el valor recalculado contradice el claim. |
| `Cannot be assessed` | No hay evidencia verificable, falta la ubicación o el canal no pudo ejecutarse. |
| `not_runnable` | El artefacto no es ejecutable en este entorno (por ejemplo, `.rda`/`.Rd`). |

Un claim sin evidencia **nunca** se presenta como verificado.

---

## Arquitectura

```
reviewer_ai/
├── cli/main.py                # Entrada `reviewer-ai review <dir>`
├── config.py                  # Carga de .env y settings
├── core/
│   ├── models.py              # Dataclasses: Claim, Verdict, Paper, ...
│   ├── citations.py           # Generación/parseo de citas
│   └── pipeline.py            # Orquestación en 6 fases
├── ingest/                    # PDF, CSV/XLSX y código
├── verification/              # Claims, verificación textual y datos/código
├── llm/                       # Proveedores, reintentos, JSON y caché
└── output/                    # Dossiers y resumen de colección

src/ai_reviewer/
├── contracts.py               # Contratos Pydantic (dossier, resumen, evidencia)
└── validation.py              # Funciones de validación deterministas
```

Fases del pipeline: ingestión → extracción de claims → verificación textual →
verificación de datos/código → dossiers → resumen de colección.

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -m adversarial -q
```

- La suite completa debe quedar verde antes de cualquier commit.
- La suite adversarial contiene fixtures hostiles (PDFs sin código, tablas
  desalineadas, contradicciones texto-tabla, scripts que fallan o exceden el
  timeout).
- Los tests de pipeline usan un LLM simulado: no requieren claves ni red.

---

## Limitaciones conocidas

- La revisión **live** requiere una clave y un `LLM_MODEL` aceptados por el
  proveedor; sin ellos se usa el modo offline o mocks.
- La extracción de tablas de PDF es frágil; si no se detecta una tabla, el canal
  textual puede quedar como `Cannot be assessed` (es el comportamiento
  esperado, no un fallo silencioso).
- El loop agentic configurable de datos/código sigue pendiente: sin semántica
  explícita de métricas, promediar columnas arbitrarias podría producir falsos
  positivos, así que no se hace.
- `.rda`/`.Rd` se marcan como `not_runnable` de forma intencional.

---

## Ética y trazabilidad

- No se inventan citas, páginas, figuras, tablas ni valores.
- Los errores de proveedor se registran sanitizados (sin claves ni cabeceras de
  autorización).
- Los claims manuales se identifican como tales en el dossier.
- Las brechas de reporte se separan de los problemas documentados en las
  fuentes.
