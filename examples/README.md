# Ejemplos de salida

Este directorio contiene una **instantánea** de los dossiers y resúmenes de
colección que genera el pipeline. Sirven para inspeccionar el formato y el nivel
de trazabilidad sin ejecutar el sistema ni configurar claves.

## Contenido

| Carpeta | Origen |
|---------|--------|
| `outputs/` | Revisión offline de los 5 papers de práctica (`--offline`). |
| `outputs_offline/` | Segunda ejecución offline de los mismos 5 papers. |
| `outputs_prueba/` | Ejecución **live** de un solo paper (01-Meigs) contra el endpoint configurado en `.env`. |

Cada carpeta conserva la estructura real del pipeline:

```
<source>/
├── dossiers/
│   ├── <paper_id>.md
│   └── <paper_id>.json
└── summary/
    ├── collection_summary.md
    └── collection_summary.json
```

En modo offline no se extraen claims: los dossiers muestran
`Cannot be assessed`, 0 claims y las brechas correspondientes. Es el resultado
esperado, no un fallo.

## Cómo regenerar los ejemplos

Desde la raíz del repositorio:

```powershell
# 1. Generar salidas (offline no requiere claves)
.\.venv\Scripts\python.exe reviewer_ai\cli\main.py review AI_Robotix_Hackathon_Papers --output outputs --offline

# 2. Copiar dossiers y resúmenes a examples/
.\.venv\Scripts\python.exe examples\scripts\export_examples.py
```

El exportador:

- Descubre todos los directorios `outputs*` de nivel superior.
- Copia únicamente `dossiers/*` y `summary/*` con extensión `.md` o `.json`.
- Nunca copia `.env`, logs ni la caché `.llm_cache/`.
- Acepta `--source <dir>` (repetible) y `--dest <dir>` para controlar el origen
  y el destino.

## Ejemplo live (paper 01)

La corrida live usa el proveedor/modelo configurados en `.env` y la caché en
disco activada por defecto. Resultado de la última ejecución (2026-12-08),
contra el endpoint local `openai_compatible` (Ollama):

- 9 claims extraídas del paper.
- 9 veredictos `Cannot be assessed`, 0 `Verified` y 0 `Contradicted`.
- Citas de página reales (páginas 1–3) y brechas que explican por qué el canal
  textual/datos no pudo confirmar cada claim.

No es un fallo: el modelo local no aportó evidencia literal ni procedencia
numérica suficiente, así que el sistema no inventó veredictos. El resultado
depende del modelo configurado; consulta
`outputs_prueba/dossiers/01_Meigs_2008_Type_2_Diabetes.md` y su JSON para ver el
detalle exacto.

