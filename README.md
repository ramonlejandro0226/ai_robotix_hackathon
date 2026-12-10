# AI Scientific Paper Reviewer

Este README es el documento principal del proyecto; `AGENTS.md` y
`PLAN_SUMMARY.md` son notas internas de desarrollo.

Revisor de colecciones de artículos científicos asistido por LLM. Extrae las
afirmaciones verificables de cada paper, las contrasta con el texto y con los
datos/código disponibles, y genera **dossiers trazables** (Markdown + JSON) y un
**resumen de colección**.

El principio central es la honestidad epistémica: **si no hay evidencia
verificable, el resultado es `Cannot be assessed`** y se registra la brecha. El
sistema nunca inventa citas, valores ni evidencia.

---

## Características

- **Trazabilidad**: la evidencia que respalda los veredictos lleva una cita en
  formato `[paper_id | pág. X, sección Y, Figura/Tabla Z]` o
  `[paper_id | archivo:línea]`. Una brecha general puede no llevar cita si no
  existe una fuente que la respalde.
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

Requisitos: Python 3.10+ (suite verificada con Python 3.15.2).
**[VERIFICAR: ejecutar también la suite con Python 3.12; esa versión no está
instalada en el entorno local disponible.]**

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En Linux/macOS sustituye `.\.venv\Scripts\python.exe` por
`./.venv/bin/python` y las barras invertidas por barras normales en los
comandos de ejemplo.

[`requirements.lock.txt`](./requirements.lock.txt) contiene las **versiones
exactas de referencia**, generadas con `pip freeze` en el entorno virtual local.
Para instalar ese conjunto de referencia, usa
`python -m pip install -r requirements.lock.txt`; para una instalación
compatible con otros entornos, usa `requirements.txt`.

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

Cada dossier incluye: resumen extractivo, claims numerados con su cita de
origen cuando se conoce, estado por claim (`Verified`, `Contradicted`,
`Cannot be assessed`), evidencia literal, brechas de reporte separadas de
problemas documentados, preguntas para autores y una recomendación determinista
con su confianza. La confianza de claims no evaluables se muestra como `n/a`
(JSON `null`).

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

## Cómo funciona

1. **Lectura.** Por cada carpeta, el sistema extrae el texto del PDF por
   página. `pdfplumber` intenta extraer también tablas y registra imágenes
   detectadas; si falla, PyMuPDF sirve como fallback de texto. Los suplementos
   PDF se leen por separado. Los CSV/XLSX se procesan como tablas (XLSX por
   hoja) y se incorporan al inventario los archivos de código compatibles que
   existan.
2. **Claims.** En una revisión live, el LLM recibe el texto en tandas de páginas
   completas, con presupuesto por defecto de unos 12 000 caracteres; una página
   individual puede excederlo. Se priorizan páginas de Results/Tablas/Figuras,
   se eliminan claims duplicados y se numeran globalmente, hasta 40 por paper.
   La extracción pide ubicación, números reportados y, cuando se conozca,
   procedencia de tabla, archivo, fila y columna.
3. **Verificación textual.** Para cada claim se recuperan fragmentos relevantes
   y el LLM propone un veredicto con cita. Solo se aceptan los veredictos
   positivos o negativos si la cita apunta a una fuente conocida y la frase
   aparece en ella tras normalizar ligaduras, espacios y guiones; una cita o
   frase no verificable degrada el resultado textual a `Cannot be assessed`.
   Las citas `archivo:línea` se validan estrictamente contra las fuentes
   conocidas.
4. **Verificación de datos (sin LLM).** Se resuelve el archivo por nombre,
   número de tabla/figura o coincidencia de contenido; las ambigüedades no se
   adivinan. Los valores se comparan dentro de una fila. Si todos coinciden, el
   canal de datos puede producir `Verified`; si solo coincide una parte, queda
   `Cannot be assessed` y se documenta una posible discrepancia con citas al
   paper y al `archivo:línea`. Las coincidencias por redondeo requieren al
   menos dos decimales o dos cifras significativas; una coincidencia numérica
   exacta se admite aunque tenga menos precisión.
5. **Figuras y código.** Las imágenes se detectan, pero no se interpretan
   visualmente: una afirmación asociada a una figura se contrasta con texto
   citable y con los datos disponibles, por ejemplo el CSV de la Figura 1B.
   Los scripts se ejecutan en un sandbox con timeout. Las cinco carpetas de
   práctica no contienen archivos `.py`, `.r` ni `.ipynb`; el sandbox está
   cubierto por tests, pero comparar la salida de un script con el valor
   reportado sigue pendiente.
6. **Correcciones.** Las correcciones de tabla, figura u hoja detectadas en un
   suplemento se registran como problema documentado y, si coinciden con la
   ubicación del claim, este queda como `Cannot be assessed`, con cita a la
   corrección cuando se puede resolver. Hay una ruta acotada que sustituye el
   valor solo si identifica tabla/figura, valor anterior y valor nuevo, y el
   valor anterior coincide con el claim (también comprueba la unidad de
   porcentaje cuando está indicada); después contrasta el valor actualizado
   con los datos disponibles. No se hacen sustituciones por inferencia.
7. **Dossier y resumen.** Se escribe un dossier por paper (`.md` y `.json`) y
   un resumen de colección; las estructuras se validan con Pydantic. Las
   evidencias y problemas documentados citan fuentes cuando estas existen; las
   brechas generales, como la ausencia de archivos de código, pueden no tener
   cita porque no hay una fuente que las respalde.

## Fallo documentado

La instantánea de `e140029` incluye una primera revisión live de Meigs:
contiene 9 claims, los 9 `Cannot be assessed`. Uno de ellos reporta `0.534`,
`0.581` y `0.01`, aunque esos valores coinciden con la fila `Sex` de la Tabla 3
en los datos del paper. Esa ejecución documentada tuvo estos problemas:

1. El modelo citaba una página con una sección; el validador histórico esperaba
   la forma canónica de página y rechazaba esa cita.
2. La comparación literal de fragmentos no toleraba saltos de línea ni
   guiones de final de línea del PDF.
3. La extracción histórica enviaba solo las primeras páginas tras superar un
   presupuesto de 24 000 caracteres, por lo que Resultados y tablas podían
   quedar fuera.
4. El verificador no podía localizar de forma conjunta varios números de un
   claim en una misma fila de datos.

Los cambios posteriores añadieron normalización de citas textuales, extracción
por tandas y comparación de varios valores en una fila. Los commits relevantes
son `3273031` (citas textuales normalizadas), `a446a02` (extracción por tandas),
`d6911f1` (varios valores en una fila), `f23e088` (resolución por ID de
tabla/figura), `a57c12b` (ranking de archivos por todos los valores) y
`18fd160` (evita la coincidencia falsa de `0.7` con `0.652` por redondeo).
Estos cambios están cubiertos por tests y por una demo offline con claims
manuales. **No se ha repetido una revisión completa con LLM después de esos
arreglos**; la demo manual no verifica extracción ni evidencia textual.

## Detalles de ejecución

- **Proveedor y modelos de una corrida live:** `LLM_PROVIDER=[COMPLETAR:
  proveedor]`, `LLM_MODEL=[COMPLETAR: modelo]`,
  `EMBEDDING_PROVIDER=[COMPLETAR: proveedor de embeddings]` y
  `EMBEDDING_MODEL=[COMPLETAR: modelo de embeddings]`. No se consultó `.env`
  para completar estos datos. Anthropic usa un embedding local; con
  `openai_compatible`, un `EMBEDDING_MODEL` vacío activa el embedding local.
  OpenAI y Google requieren un modelo de embeddings configurado.
- **Versiones:** `requirements.lock.txt` fija las versiones del entorno local;
  la suite actual se ejecutó con Python 3.15.2. La verificación con Python 3.12
  queda pendiente como indica el marcador de Instalación.
- **Servicios externos:** en modo live se contacta el proveedor de chat y, si
  está configurado, el proveedor de embeddings. `--offline` no llama a esos
  proveedores ni ejecuta código. Los embeddings locales tampoco usan red.
- **Estimación para los 5 papers de práctica (calculada, no medida con un LLM):**
  los cinco PDFs suman aproximadamente 289 656 caracteres y forman unas 33
  tandas de extracción de 12 000 caracteres. Con prompts e inventario de datos,
  se estiman ≈95 000 tokens de entrada para extracción. La verificación hace
  una llamada de chat por claim: hasta 200 claims (40 por paper), unos 4 000
  tokens cada una. El máximo estimado es ≈233 llamadas de chat y ≈895 000
  tokens (menos de un millón). No incluye solicitudes de embeddings remotos ni
  reintentos. A 3–10 segundos por llamada de chat secuencial, son ≈12–39
  minutos, sin contar esperas por reintentos. **[COMPLETAR: sustituir por el
  tiempo medido si se ejecuta una revisión live completa.]**
- **Costo:** tokens facturables × precio del proveedor y modelo. Una capa
  gratuita puede reducirlo a $0 mientras se respeten sus límites; la caché en
  disco evita repetir solicitudes ya guardadas.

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
