# AI Scientific Paper Reviewer - Plan Summary

## Project Status: Phases 1–9 completed; data/code agentic loop remains blocked

The original baseline notes below document initial project setup and are not
proof that the hackathon's full end-to-end criteria are complete. The current
implementation status and remaining work are recorded in the build log.

### Overview
Building a Python-based AI system for reviewing scientific article collections using LLM models and cloud embeddings. The system processes papers from `data/` directory, verifies if evidence supports claims, and generates traceable review dossiers.

### ✅ Accomplished

#### Architecture Complete
- 21 Python modules created across 8 directories
- Multi-provider LLM support (OpenAI, Anthropic, Google Gemini)
- Configurable embeddings per provider
- Subprocess sandbox with 30s timeout (no Docker required)
- Dual output format: Markdown + JSON

#### Core Features Implemented
| Feature | Status |
|---------|--------|
| Mandatory traceability | `[paper_id | pág. X, sección Y, Figura/Tabla Z]` format |
| Data/code review | Safe execution with timeout, metric recalculation |
| Per-paper dossiers | `outputs/dossiers/<paper_id>.md` + `.json` |
| Collection summary | `outputs/summary/collection_summary.md` + `.json` |
| Multi-provider LLM | `.env` configurable: `LLM_PROVIDER` / `LLM_MODEL` |
| Embeddings config | `.env`: `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` |
| Subprocess sandbox | 30s timeout, isolated temp directory, stdout/stderr capture |
| R environment detection | `shutil.which("Rscript")`, `.rda`/`.Rd` → `not_runnable` |
| Output dual format | Human-readable Markdown + structured JSON |

#### Files Created
```
requirements.txt           # 20+ dependencies (pymupdf, pandas, openai, etc.)
.env.example               # Configuration template
reviewer_ai/              # Main package (21 modules)
  ├── __init__.py          # Package init
  ├── config.py            # Settings loader from .env
  ├── core/               # Core functionality
  │   ├── __init__.py
  │   ├── models.py        # Dataclasses: Claim, Evidence, Verdict, Paper, CollectionSummary
  │   ├── citations.py     # [paper_id | ...] format parser/generator
  │   └── pipeline.py      # Orchestrator: phases 1-6
  ├── ingest/             # Source parsing
  │   ├── __init__.py
  │   ├── pdf_parser.py    # PyMuPDF/pdfplumber: text by page, tables, figures
  │   ├── data_parser.py   # pandas: CSV/XLSX/XLS → DataFrames
  │   └── code_parser.py   # .py/.R/.ipynb detection; .rda/.Rd → not_runnable
  ├── verification/       # Verification logic
  │   ├── __init__.py
  │   ├── claim_extractor.py   # LLM claim extraction via JSONL
  │   ├── textual_verifier.py  # Embeddings + LLM re-ranking
  │   └── code_data_verifier.py # Sandbox execution + metric recalculation
  ├── llm/               # Multi-provider LLM abstraction
  │   └── provider.py      # OpenAI/Anthropic/Google (chat + embeddings)
  └── output/            # Output writers
      ├── __init__.py
      ├── dossier_writer.py    # Markdown + JSON per paper
      └── summary_writer.py    # Collection summary MD + JSON
├── AI_Robotix_Hackathon_Papers/  # 5 practice papers (already on disk)
│   ├── 01_Meigs_2008_Type_2_Diabetes/
│   ├── 02_Cohen_2018_CancerSEEK/
│   ├── 03_Strittmatter_1993_APOE_Alzheimers/
│   ├── 04_Parsons_2008_Glioblastoma/
│   └── 05_Mathys_2019_Alzheimers_Single_Cell/
├── outputs/               # Generated outputs
│   ├── dossiers/ 5 papers
│   ├── summary/ collection_summary*
│   └── logs/
└── test_pipeline.py       # Pipeline test script
```

### ✅ Pipeline Phases (8 Total)

| Phase | Module | Tested |
|-------|--------|--------|
| 0 | Esqueleto y configuración | ✅ Complete |
| 1 | Ingestión (PDF, datos, código) | ✅ Tested: PDF parsed, CSV parsed, .rda/.Rd → not_runnable |
| 2 | Extracción de claims (LLM) | ✅ Module ready (needs API key) |
| 3 | Verificación textual | ✅ Module ready |
| 4 | Sandbox código y datos | ✅ executor.py with 30s timeout |
| 5 | Dossier por paper | ✅ 5 dossiers por ejecución offline (MD + JSON) |
| 6 | Resumen colección | ✅ collection_summary.md + .json generated |
| 7 | CLI y orquestación | ✅ main.py + pipeline.py |
| 8 | Tests y documentación | ✅ Structure in place |

### ✅ Requirements Met

1. **Trazabilidad obligatoria**: Every assertion/verdict includes `[paper_id | pág. X, sección Y, Figura/Tabla Z]` or `[paper_id | archivo:línea]`
2. **Revisión de datos y código**: Safe execution with timeout, classifies as verified/failed/not_runnable
3. **Dossier por paper**: `outputs/dossiers/<paper_id>.md` with full traceability
4. **Multi-proveedor LLM**: Configurable via `.env`: `LLM_PROVIDER` and `LLM_MODEL` (openai/anthropic/google)
5. **Modelo de embeddings**: Configurable via `.env` with default per provider
6. **Sandwich**: `subprocess` with timeout (30s), isolated directory, no Docker
7. **Formato salida**: Both — Markdown for human reading and JSON for `collection_summary.py` and validation
8. **Entorno R**: Dynamic detection at runtime with `shutil.which("Rscript")`. If R not available, auto-marked as `not_runnable` indicating missing R runtime.

### 📊 Pipeline Execution Results

```
📦 Fase 1: Ingestión y parseo de sources...
   Encontradas 5 carpetas de papers.
   Procesando paper: 01_Meigs_2008_Type_2_Diabetes
   ... (all 5 papers processed)
📝 Fase 5: Escribiendo dossiers individuales...
📊 Fase 6: Generando resumen de colección...

--- Resumen por paper ---
  01_Meigs_2008_Type_2_Diabetes: {}
  02_Cohen_2018_CancerSEEK: {}
  03_Strittmatter_1993_APOE_Alzheimers: {}
  04_Parsons_2008_Glioblastoma: {}
  05_Mathys_2019_Alzheimers_Single_Cell: {}

Pipeline completed successfully!
Total papers: 5
Total claims: 0 (expected without API keys)
Verified: 0
Failed: 0
Inconclusive: 0
Not runnable: 0

✅ outputs/dossiers/ - 5 paper dossiers (MD + JSON)
✅ outputs/summary/ - collection_summary.md + .json
✅ outputs/logs/ - Ready for JSONL logging
```

### 🚀 How to Run (After API Key Setup)

```bash
# 1. Configure .env with your API keys
#    LLM_PROVIDER=openai
#    OPENAI_API_KEY=sk-...
#    Or: LLM_PROVIDER=google
#    GOOGLE_API_KEY=...

# 2. Run the reviewer
python3 reviewer_ai/cli/main.py review AI_Robotix_Hackathon_Papers --output outputs

# 3. Review results
# - outputs/dossiers/ - 5 individual paper dossiers
# - outputs/summary/ - Global collection summary
# - outputs/logs/ - Detailed execution logs
```

### 📝 Next Steps

1. **Obtain API keys** from your chosen LLM provider (OpenAI, Anthropic, or Google)
2. **Configure `.env`** file with appropriate settings
3. **Execute the pipeline** as shown above
4. **Review generated dossiers** and collection summary
5. **Iterate** on claim extraction prompts if needed

### 🛠️ Technical Notes

- Python actual del entorno: 3.15.2 (no es requisito del proyecto)
- Key dependencies: pymupdf, pdfplumber, pandas, openpyxl, nbformat, pydantic, python-dotenv
- OpenAI usa el cliente v1+ actual
- Sandbox uses subprocess isolation, no Docker required
- All citation formats validated against `[paper_id | ...]` pattern
- Non-executable files (.rda, .Rd) automatically classified as `not_runnable`

---

## Build log (Fase 0 → actual)

### Fase 1 — suite roja en verde ✅ (commit `3d2ff15`)

Implementadas las 8 funciones de `src/ai_reviewer/validation.py` en el orden del docstring:

| Función | Comportamiento clave |
|---------|----------------------|
| `audit_paper_sources` | Inventario real (PDF/código/datos) con `MISSING_CODE`/`MISSING_DATA`/`MISSING_EVIDENCE`; nunca inventa archivos |
| `parse_data_table` | Compara nº de columnas por línea contra la cabecera → truncadas/desalineadas = `unparseable` + `UNPARSEABLE_TABLE` |
| `run_sandboxed` | Copia el script a un temp dir (nunca ejecuta dentro de la carpeta del paper), timeout duro, `.rda`/`.Rd` → `not_runnable`, `Rscript` dinámico |
| `assess_claim` | Contradicción → `FAILED` citando todas las piezas; solo soporte → `VERIFIED`; nada → `Cannot be assessed` con gaps y sin evidencia; citas fuera de `known_citations` → gap |
| `sanitize_llm_verdict` | Citas fabricadas → downgrade a `Cannot be assessed` + `MISSING_EVIDENCE`; `ValidationError` ante JSON malformado |
| `compare_reported_vs_recomputed` | Tolerancia explícita `1e-3`; discrepancia → `FAILED` con evidencia de ambas fuentes y valores en `notes` |
| `split_reporting_gaps` | Dos canales disjuntos |
| `summarize_verdicts` | Determinista, ≤150 palabras con `count_words` |

- Se quitó el marcador `tdd_red` a los 11 tests ya verdes (nunca se re-adda).
- `AGENTS.md` actualizado: green gate = **99** tests.
- Comandos: `python3 -m pytest -m "not tdd_red" -q` → 99 passed; `python3 -m pytest -m adversarial -q` → 11 passed.

**Decisión:** `run_sandboxed` devuelve `reason="Execution timeout after Ns"` (contiene la palabra `timeout` literal, como exige el contrato `ExecutionResult`).


### Fase 2 — fixes de la capa legacy ✅

- Unificada la gramática de citas legacy con `CITATION_RE`; `Claim.trace_citation()` ahora produce citas canónicas y verificables.
- Reparada la verificación textual (prompt único, validación de citas, contexto por páginas con truncamiento visible) y extracción JSONL con aviso `TRUNCATED_TEXT`.
- Corregidos el parser R/Rd, lectura de suplementos, clasificación de notebooks, timeout configurable y consolidación de un veredicto por claim.
- Corregidos CLI y renderizadores: el resumen se escribe una vez y retorna rutas; formato de porcentajes y compatibilidad de f-strings anteriores a Python 3.12.
- Migrado OpenAI a la API de cliente actual; Anthropic conserva roles y usa fallback local determinista de embeddings; Google recibe el historial completo.
- Model IDs ya no tienen defaults obsoletos: `LLM_MODEL` y `EMBEDDING_MODEL` se configuran explícitamente en `.env`.
- Añadidas regresiones con LLM/SDK completamente mockeados. Verificación: `python3 -m pytest -m "not tdd_red" -q` → **174 passed**; suite adversarial → **11 passed**.
- `.env` se confirmó ignorado por Git; no se usó red ni claves reales.

**Decisiones:** el fallback de Anthropic es un vector local bag-of-words con hashing SHA-256 (256 dimensiones, normalizado), sin enviar texto ni depender de una API de embeddings; se documenta como fallback ligero, no como embedding semántico. Los modelos quedan obligatorios por configuración para evitar nombres que envejecen.

### Fase 3 — recuperación textual con citas verificables ✅; loop de datos/código bloqueado

- Recuperación semántica por chunks de página/sección; usa embeddings configurados y fallback local determinista cuando no hay servicio disponible.
- Cada cita se valida contra páginas extraídas del PDF, secciones detectadas, líneas de archivos existentes y suplementos PDF con nombre de archivo. Figuras/tablas requieren que exista una imagen/tabla extraída en esa página.
- Todo resultado del LLM se normaliza al contrato `ClaimVerdict` y pasa por `sanitize_llm_verdict`; los fragmentos se aceptan solo si aparecen literalmente en la fuente citada.
- Añadidas regresiones para figuras/secciones fantasma, citas y fragmentos fabricados, cita real de figura, recuperación semántica y suplementos.
- Verificación: suite verde → **181 passed**; suite adversarial → **11 passed**.

**Bloqueo documentado:** el loop agentic configurable de datos/código no es seguro de generalizar todavía. El formato de claims no declara con precisión qué script, columnas, unidades ni transformación respaldan cada número; promediar columnas arbitrarias puede crear falsos `verified`. Se mantiene el chequeo determinista existente y se avanzará a la capa de contratos/salidas sin fingir que ese loop está hecho.

### Fase 4 — contratos, dossiers y resumen de colección ✅

- Ampliados los contratos Pydantic para claims numerados, citas de origen, estado de datos/código, preguntas a autores, separación entre problemas documentados e información faltante, recomendación/confianza y afirmaciones de colección.
- Los escritores validan `PaperDossier` y `CollectionSummary` antes de guardar MD/JSON. El renderer presenta `failed` como `Contradicted` y degrada positivos legacy sin cita/evidencia literal a `Cannot be assessed`.
- La recomendación se deriva de reglas deterministas en `derive_recommendation()`; resumen colectivo detecta veredictos contrapuestos y datos compartidos por hash/nombre desde `sources.csv`, y cita afirmaciones globales.
- Se añadieron tests de contratos y salidas, y se ajustó el test legacy para el descarte de claims vacíos.
- Verificación final de fase: `python3 -m pytest -m "not tdd_red" -q` → **191 passed**; `python3 -m pytest -m adversarial -q` → **11 passed**; `git diff --check` limpio.

**Pendiente explícito:** el loop agentic configurable de datos/código sigue bloqueado por la falta de relaciones fiables claim→script/columnas/unidades/transformación. La verificación conservadora existente no debe interpretarse como dicho loop.

### Fase 5 — offline, integración y cierre ✅

- Añadido `--offline`: procesa y escribe salidas contractuales sin llamar al LLM; declara explícitamente que no se extrajeron/verificaron claims. También omite la ejecución de código para mantener el modo realmente offline y reporta esa limitación como gap.
- `tests/test_pipeline.py` ahora es una prueba de integración con llamadas LLM mockeadas, más una prueba CLI offline que verifica que no se invoquen extracción, verificación textual ni ejecución de código.
- La CLI documentada como `python3 reviewer_ai/cli/main.py` ahora funciona directamente desde la raíz del repo. Los errores al escribir dossiers/resumen validados ya no se ocultan como éxito.
- Ejecución offline sobre los 5 papers de práctica: produjo 5 dossiers y el resumen; 0 claims, 0 veredictos positivos. Todas las limitaciones quedaron documentadas y el resumen incluye citas de fuentes existentes para sus brechas.
- Se intentó la ejecución live sobre los mismos 5 papers: Google rechazó la clave configurada (`API_KEY_INVALID`). Se generaron 5 dossiers con 0 claims y 0 `Verified`; no fue posible revisar claims reales hasta configurar una clave válida.
- Verificación final: `python3 -m pytest -q` → **196 passed**; `git diff --check` limpio; instalación limpia completada en `.venv`; `nbformat>=5.11.1` y `google-genai>=1.0.0` se instalan.
- Python 3.10 no está instalado en el entorno (solo Python 3.15.2). Se realizó una instalación limpia en `.venv` y `pip check` quedó verde.

### Fase 6 — revisión numérica determinista y paquete ✅

- `Claim` y `ExtractedClaim` ahora incluyen provenance numérica opcional: valor,
  unidad, ubicación de origen, archivo candidato y fila/columna.
- El canal de datos resuelve candidatos por nombre/ruta/contenido; ambigüedad
  permanece como `Cannot be assessed` con `datos no localizables`.
- Se eliminaron las recalculaciones por medias arbitrarias. Solo se permiten
  coincidencias explícitas de celda o métricas nombradas de forma inequívoca.
- Se añadieron comprobaciones internas de sumas de conteos, confianza y
  consistencia de estimaciones.
- Los dossiers usan resumen extractivo del abstract y preguntas específicas
  derivadas de contradicciones/faltantes. La recomendación baja la confianza
  cuando no existe evidencia evaluada.
- Google migra a `google-genai`; `nbformat` acepta 5.11.1 y `rpy2` se movió a
  `requirements-r.txt` como dependencia separada.

**Pendiente:** ejecutar una revisión live real requiere una clave y model IDs
válidos. Sin ella, el CLI offline y los mocks son la única verificación activa.
El intento limitado al paper 01 fue realizado con el venv limpio y el adaptador
corregido; Google respondió `API_KEY_INVALID`, por lo que no se generaron claims
reales ni se presentó ningún veredicto como Verified.

### Fase 7 — normalización de Table/Figure y celdas deterministas ✅

- Añadida `normalize_table_figure_id()` para convertir etiquetas del LLM a IDs
  canónicos (`3`, `1B`, `S3`) y devolver `None` ante basura o vacío.
- `Claim.trace_citation()` normaliza defensivamente y nunca lanza `ValueError`;
  dossier y data verifier protegen todas las llamadas.
- El prompt incluye el inventario real de datos con cabeceras y primeras etiquetas,
  y pide literalidad para `data_file`, `row` y `column`.
- La verificación numérica lee la celda indicada y aplica redondeo según los
  decimales reportados. Fila/columna inexistentes o ambiguas quedan como
  `Cannot be assessed`.
- La coincidencia por contenido usa valores numéricos, no subcadenas de texto.
  XLSX multi-hoja requiere hint inequívoco de hoja.
- Las correcciones de suplementos sólo se aplican a la tabla/figura nombrada y
  al valor antiguo reportado; pasajes sueltos no sustituyen claims.
- Añadidos tests de normalización, Tabla 3 de Meigs, redondeo, ambigüedad,
  correcciones, contenido numérico, XLSX y integración con LLM mockeado.

**Pendiente live:** la clave Google configurada fue rechazada con
`API_KEY_INVALID`; no existe una clave/modelo confirmado para una revisión real
del paper 01.

### Fase 8 — compatibilidad, resiliencia y cierre offline ✅

- `copy.replace` fue reemplazado por `dataclasses.replace`; se eliminó el uso
  exclusivo de Python posterior a 3.10 detectado en los paquetes.
- Las correcciones de suplementos ahora extraen tabla/figura/hoja/columna
  corregida de texto normal y pegado por PDF. Las correcciones estructurales
  producen hallazgos documentados y bajan el claim a `Cannot be assessed`.
- Chat y embeddings usan reintentos acotados ante 429/5xx/timeouts; los errores
  de autenticación no se reintentan y los mensajes guardados están sanitizados.
- Entorno: `pip check` limpio y 212 tests verdes con el Python del `.venv`.
- Offline: 5 dossiers y resumen generados en `outputs_offline` sin errores.
- Live: no se ejecutó porque la clave del provider correspondiente no está
  definida o está vacía según el chequeo seguro de `.env`; no se imprimieron ni
  registraron secretos.

### Fase 9 — reintentos seguros y correcciones de suplementos ✅

Cuatro pasos, cada uno con tests escritos antes del arreglo (se confirmó que
fallaban por el motivo correcto) y un commit independiente. La suite pasó de
**212** a **243 tests verdes** (31 regresiones nuevas), sin tocar aserciones
existentes.

| Paso | Cambio | Commit |
|------|--------|--------|
| 1 | `_is_auth_error` decide por código HTTP 401/403 o frases exactas; nunca por subcadenas numéricas. Un 429 con "14031" o un 503 con "5401abc" ya se reintentan. | `f387c23` |
| 2 | Espera base 2 s exponencial con jitter y tope de 60 s; usa `Retry-After` o "retry in Ns" del proveedor (tope 60 s); `LLM_MAX_ATTEMPTS` y `LLM_RETRY_BASE_SECONDS` documentados en `.env.example`. | `8960026` |
| 3 | `_status_code` lee también `.code` entero válido (excepciones de Google); `_safe_error_summary` redacta tokens tras `Bearer` y `Authorization:`, además de `api_key=`, `sk-...` y `AIza...`, incluidos valores entrecomillados. | `268266d` |
| 4 | `Supplementary Table N` registra solo `S<N>`; las hojas se extraen de nombres entrecomillados y se comparan por igualdad exacta con la hoja real, no por subcadena del archivo. | `795625c` |

Detalles de la corrección de suplementos:

- Mathys: `author_correction.pdf` produce `tables=["S2"]` y
  `sheets=["Ex","In","Ast","Oli","Opc","Mic"]`; un claim de la Tabla 2
  principal ya no se marca. Se conserva la detección de las columnas
  `early.pathology.mean` / `late.pathology.mean`.
- Meigs: se conserva Tabla 2 y Figura 1A; Tabla 3 y Figura 1B siguen sin
  marcarse.
- Como compatibilidad con fuentes sin comillas, si no hay nombres
  entrecomillados se usa una lista estricta separada por comas/`and` que se
  detiene ante la primera cláusula de prosa; nunca se añaden palabras sueltas.

Verificación final:

- `.\.venv\Scripts\python.exe -m pytest -q` → **243 passed**.
- `.\.venv\Scripts\python.exe reviewer_ai\cli\main.py review
  AI_Robotix_Hackathon_Papers --output outputs_offline --offline` → 5 dossiers
  y resumen, 0 claims, sin errores.
- `.env` existe y `LLM_PROVIDER`, `LLM_MODEL`, `EMBEDDING_PROVIDER`,
  `EMBEDDING_MODEL` y la clave del provider están definidas y no vacías (solo
  se comprobó presencia, sin imprimir valores).
- Corrida live sobre una copia del paper 01 (`una_prueba`): Google respondió
  HTTP 400 `INVALID_ARGUMENT` / `API_KEY_INVALID` ("API key not valid"). No se
  reintentó (error no reintentable), no se registró ningún secreto y se generó
  un dossier honesto con 0 claims. Al no completarse la extracción real, la
  auditoría de citas/veredictos de `outputs_prueba` no aplica.
- Pendiente: una clave válida y model IDs aceptados por el provider para
  ejecutar y auditar una revisión real con claims.

### Fase 10 — robustez de parsing, caché y claims manuales ✅

Cinco pasos, cada uno con tests escritos antes del arreglo y un commit
independiente. La suite pasó de **252** a **281 tests verdes** (29 regresiones
nuevas), sin debilitar aserciones existentes.

| Paso | Cambio | Commit |
|------|--------|--------|
| 1 | `reviewer_ai/llm/json_utils.py::parse_llm_json` acepta JSONL, arrays y bloques cercados; recupera objetos individuales con `raw_decode` y nunca lanza. Extracción y verificación textual lo usan. | `ac32ef8` |
| 2 | Caché en disco de chat y embeddings con clave sha256 sobre proveedor/modelo/mensajes/temperatura/max_tokens; escritura atómica, archivos corruptos ignorados, `LLM_CACHE`/`LLM_CACHE_DIR`, `--no-cache` en la CLI. | `cb2cc99` |
| 3 | `--claims-file` con claims manuales validados por `ExtractedClaim`; los inválidos se descartan con gap; los papers no listados conservan la extracción normal; dossiers marcan `claims_source=manual`; offline registra que el canal textual no se evaluó. | `abb6068` |

- El parser tolerante cubre respuestas con ```json ... ```, arrays de objetos,
  varios objetos JSONL y texto basura alrededor; si no hay objeto recuperable
  devuelve `[]`.
- La caché solo cachea embeddings de endpoint (el fallback local determinista
  no se cachea), omite respuestas vacías y no propaga errores de E/S.
- El caso Meigs Tabla 3 se cubrió con claims manuales: `0.581` en la fila `Sex`
  y columna `c_statistic_with_score` → `Verified`; `0.59` → `Contradicted`.
- Un bug de estado entre tests (la CLI dejaba `LLM_CACHE=on` en el entorno) se
  corrigió guardando y restaurando el valor previo.
- Verificación: `python3 -m pytest -q` → **281 passed**; suite adversarial →
  **11 passed**.

#### Pasos 4–5 — documentación, ejemplos y corrida live ✅

- `README.md` en español con instalación, configuración (incluidas
  `LLM_CACHE`/`LLM_CACHE_DIR`), uso con `--offline`, `--no-cache` y
  `--claims-file`, formato de salida, estados, arquitectura, tests y
  limitaciones.
- `examples/README.md` + `examples/scripts/export_examples.py`: exporta
  `dossiers/` y `summary/` de cada `outputs*` a `examples/`, sin copiar `.env`,
  logs ni caché. Los ejemplos incluyen las salidas offline de los 5 papers y la
  corrida live del paper 01.
- La corrida live del paper 01 (`una_prueba`, endpoint local
  `openai_compatible`/Ollama) terminó sin errores: **9 claims extraídas**, todas
  `Cannot be assessed` (0 `Verified`, 0 `Contradicted`), con citas de página
  reales y brechas explícitas. No se inventaron veredictos ni se registraron
  secretos.
- Verificación final: `python3 -m pytest -q` → **281 passed**; suite adversarial
  → **11 passed**; `git diff --check` limpio; escaneo de secretos en las salidas
  sin coincidencias.

### Fase 11 — cobertura textual, claims multinuméricos y confianza ✅

La suite pasó de **281 a 295 tests verdes** (14 pruebas nuevas), sin modificar
aserciones anteriores. `pip check` ya estaba limpio al iniciar esta fase.

| Cambio | Commit |
|--------|--------|
| Citas verbatim normalizadas con NFKC, ligaduras, comillas/guiones tipográficos, espacios y guiones de fin de línea; validación del dossier usa la misma regla. | `3273031` |
| Confianza nula para claims no evaluables, `n/a` en Markdown y promedio de recomendación solo sobre confianzas disponibles. | `916eecc` |
| `reported_values` validado con Pydantic, comparación de todos los números en una misma fila, discrepancias parciales documentadas y provenance incluido en el JSON. | `d6911f1` |
| Extracción page-aligned del PDF completo en tandas, prioridad Resultados/Tablas/Figuras, deduplicación y numeración global; límites configurables (12 000 chars/40 claims) y canonicalización de cita de página comprobada. | `a446a02` |

- Los IDs de sección de una cita de página se descartan y se conserva la página
  canónica solo si el PDF fuente existe y esa página está en el inventario.
  Figure/Table se preservan únicamente cuando esa combinación está registrada;
  citas de archivos mantienen resolución estricta.
- Los PDFs en disco usan los límites configurables nuevos. Se mantiene la ruta
  de compatibilidad histórica (24 000 chars, una sola extracción acotada) para
  callers de prueba/legacy que construyen `Paper` sin un archivo PDF existente.
- `.env.example` y README documentan `CLAIM_EXTRACT_BUDGET_CHARS`,
  `CLAIM_EXTRACT_MAX_CLAIMS` y `EVIDENCE_CONTEXT_MAX_CHARS`. Un recorte de
  evidencia se registra solo si ocurrió; alcanzar el límite de claims genera
  un gap `TRUNCATED_TEXT`.
- Ejecución offline final: **5 dossiers JSON y el resumen de colección**
  generados en `outputs_offline/`; no se llamaron providers.
- El preflight live confirmó presencia de `.env`, provider, modelo y la
  credencial correspondiente (solo estados booleanos). El intento único de
  Meigs no terminó tras más de 15 minutos; se detuvo el proceso sin una
  respuesta final. `outputs_prueba/` no cambió y sus archivos preexistentes no
  se atribuyen a este intento ni se auditaron como resultado actual. Pendiente:
  confirmar que el endpoint LLM está respondiendo y volver a ejecutar/auditar
  Meigs una sola vez.

### Fase 12 — límites LLM y resolución numérica conservadora ✅

- Los clientes OpenAI, OpenAI-compatible, Anthropic y Google reciben el
  timeout configurable `LLM_REQUEST_TIMEOUT` (60 segundos por defecto) y se
  desactivaron los reintentos internos de SDK para dejar el control al wrapper.
- Los archivos de datos se resuelven por ID de tabla/figura con límites de
  nombre; la búsqueda por contenido evalúa todos los valores reportados y
  selecciona solo un candidato con puntuación única máxima.
- Una comparación por redondeo necesita al menos dos decimales o dos cifras
  significativas. Los valores menos precisos que solo coinciden al redondear
  quedan como `Cannot be assessed` con una brecha explícita; las coincidencias
  exactas y el redondeo con precisión suficiente se conservan.
- Regresiones escritas primero fallaron como se esperaba para ranking
  multivalor y precisión insuficiente. La suite completa pasó de **295** a
  **307 tests verdes**; la suite dirigida del resolver terminó con **20
  passed**.
- Commits: `09a3ece` (timeout LLM), `f23e088` (IDs de tabla/figura),
  `a57c12b` (ranking de valores), `18fd160` (precisión mínima) y `ad963b8`
  (expectativas de clientes compatibles con el timeout).
- El preflight no reveló valores y confirmó que `.env`, provider, modelo y la
  clave correspondiente están configurados, pero falta `EMBEDDING_MODEL`,
  requerido para el proveedor configurado; por ello no se ejecutó una corrida
  live nueva sobre Meigs ni se atribuyeron outputs antiguos a esta tarea.
- `.env` sigue ignorado por Git. Pendiente: definir el modelo de embeddings y,
  con el endpoint confirmado, ejecutar y auditar una revisión live de Meigs.
