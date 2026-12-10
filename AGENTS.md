# AI Robotix Hackathon - Reviewer Agent Guide

## Quick Start

| Command | Description |
|---------|-------------|
| `python3 -m pip install -r requirements.txt` | Install dependencies, including `pytest` |
| `python3 -m pytest -q` | Green gate: suite actual debe quedar verde |
| `.\.venv\Scripts\python.exe -m pytest -q` | Green gate obligatorio en Windows |
| `python3 -m pytest -m adversarial -q` | Hostile suite: 11 tests, all green since `validation.py` landed |
| `python3 reviewer_ai/cli/main.py review AI_Robotix_Hackathon_Papers --output outputs [--offline] [--no-cache] [--claims-file claims.json]` | Review the 5 practice papers; live mode needs a valid API key and model IDs |
| `copy .env.example .env` then fill keys and model IDs | Setup environment (required for live LLM calls) |

## Project Structure

| Directory | Purpose |
|-----------|---------|
| `src/ai_reviewer/` | **New** contract layer (Pydantic). `contracts.py` + `validation.py` both implemented (8 behaviour functions) |
| `tests/` | Contract, hardening, adversarial, mocked/offline pipeline suites + hostile fixtures |
| `reviewer_ai/` | Legacy pipeline (dataclasses, not Pydantic). Do not migrate it silently |
| `AI_Robotix_Hackathon_Papers/` | 5 practice papers: 01-Meigs, 02-Cohen, 03-Strittmatter, 04-Parsons, 05-Mathys |
| `outputs/` | Generated outputs: `dossiers/`, `summary/`, `logs/` |
| `examples/` | Snapshot de dossiers/resumen generados + `scripts/export_examples.py` para regenerarlos |
| `README.md` | Guía de usuario en español: instalación, configuración, uso, salidas y limitaciones |
| `opencode.json` | Defines the `test-builder` and `red-team-breaker` subagents and their permissions |
| `pytest.ini` | `testpaths = tests`, `pythonpath = src .`, custom markers |
| `requirements.txt` | 20+ deps incl. pymupdf, pandas, openai, anthropic, google-genai, pydantic, pytest |
| `.env.example` | Template: `LLM_PROVIDER`, `LLM_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `LLM_REQUEST_TIMEOUT`, `LLM_MAX_ATTEMPTS`, `LLM_RETRY_BASE_SECONDS`, `SANDBOX_TIMEOUT`, paths |

## Current Build Status

- **Latest verification:** `.\.venv\Scripts\python.exe -m pytest -q` → **307 passed**.
- Textual quotes tolerate NFKC ligatures, line-wrap hyphens, whitespace, case, and typographic quote/dash variants while preserving the 12-character minimum. Section-only citation details are dropped only when the cited page exists in the on-disk paper PDF; file citations remain strict.
- Claims can carry `reported_values` with optional row/column/label provenance. All values must match within one unambiguous data row; partial matches stay unassessed and become documented discrepancies. Dossier JSON preserves this provenance.
- Full on-disk papers are extracted in page-aligned batches, with Results/Table/Figure pages prioritized, global deduplication/numbering, configurable `CLAIM_EXTRACT_BUDGET_CHARS` (default 12000) and `CLAIM_EXTRACT_MAX_CLAIMS` (default 40). Evidence context defaults to 12000 characters and records only actual truncation.
- `Cannot be assessed` verdicts render confidence as `n/a` and serialize it as JSON `null`; Verified/Contradicted retain numeric confidence.
- **Historical live attempt:** a Meigs review remained active for over 15 minutes and was stopped; existing `outputs_prueba` files predate it and were not audited as its results. Provider requests now have a configurable 60-second default timeout. A fresh live run was skipped because the required `EMBEDDING_MODEL` is unset.
- Phase 1 validation functions and adversarial tests are implemented.
- Phase 2 legacy citation, extraction, verification, pipeline, output, and provider fixes are implemented.
- Phases 1–3 are implemented: validation, legacy fixes, and page/section retrieval with citations checked against extracted, existing sources. Positive/negative textual verdicts require an exact quote; figures/tables are accepted only when extracted from the actual PDF.
- Phase 4 is implemented: Pydantic dossiers and collection summaries are validated before writing; claims are numbered and cited when an extracted source location is known; reporting problems and missing information are separate; recommendations are deterministic; collection summaries cite conflicts, shared sources, gaps, and evidence needed.
- Phase 5 is implemented: `--offline` completes ingestion and validated output without LLM calls or executing code files; it records that claims and code were not assessed. `tests/test_pipeline.py` covers mocked-LLM and offline CLI runs.
- LLM responses are parsed tolerantly (`reviewer_ai/llm/json_utils.py`): JSONL, arrays and fenced blocks are accepted and per-object recovery is used; malformed responses never raise. Chat and endpoint embeddings have an opt-in disk cache (`LLM_CACHE`, `LLM_CACHE_DIR`, `--no-cache`).
- `--claims-file` accepts manual claims (`{paper_id: [...]}` or a list for a single paper), validates them with `ExtractedClaim`, discards invalid entries with a reporting gap, and marks dossiers with `claims_source=manual`. Papers not listed keep normal LLM extraction; offline runs record that the textual channel was not assessed.
- The live five-paper run was attempted, but the configured Google key was rejected. It wrote five honest 0-claim dossiers with no `Verified` findings. A usable key is still needed for a real manual review of those papers.
- A later single-paper live attempt (paper 01) was also rejected with HTTP 400 `API_KEY_INVALID`; it produced a 0-claim dossier, did not retry the auth failure, and logged no secret.
- A prior live single-paper run against the locally configured `openai_compatible` endpoint (Ollama, 2026-12-08) completed normally: 9 claims extracted, all `Cannot be assessed` (0 `Verified`, 0 `Contradicted`). This is historical output captured in `examples/outputs_prueba/`, not the latest attempt.
- Numeric claims now carry optional structured provenance (`reported_value`, `unit`, `source_location`, `data_file`, `row`, `column`) and are Pydantic-validated. Ambiguous or missing data files degrade to `Cannot be assessed`.
- Data verification resolves table/figure IDs with filename boundaries or ranks content matches across all reported values; ties remain `Cannot be assessed`. Rounded matches require at least two decimal places or two significant figures (exact matches are still accepted); arbitrary column means do not create `Verified` verdicts.
- Offline dossiers use an extractive abstract summary and explicit insufficient-evidence recommendation confidence.
- Table and figure labels extracted by the LLM are normalized by `normalize_table_figure_id()`; malformed labels downgrade to no citation instead of raising.
- Numeric claims with row/column provenance compare the indicated cell with explicit decimal rounding; 0.58 may match 0.581 but 0.59 contradicts it.
- Data files and XLSX sheets must resolve unambiguously. Arbitrary column means are not verdict evidence.
- Named supplements are parsed as directed corrections only when the table/figure and old value match.
- Supplement corrections are also detected as structural/documented findings (tables, figures, sheets and reversed columns), even when no old/new numeric pair exists. `Supplementary Table N` registers only `S<N>` (never bare `N`), and worksheet targets come from quoted names matched by exact sheet name rather than file-name substrings.
- Chat and embedding provider calls retry 429/5xx/timeouts with bounded exponential jitter. Auth classification uses HTTP 401/403 (or exact phrases), never numeric substrings; `Retry-After` / "retry in Ns" hints are honoured and capped at 60s. `LLM_MAX_ATTEMPTS` and `LLM_RETRY_BASE_SECONDS` configure attempts and the 2s base; errors are sanitized (`Bearer`, `Authorization`, `api_key=`, `sk-...`, `AIza...`) in dossiers.
- The environment only has Python 3.15.2; `python3 -m pip check` reports no broken requirements, and a clean `.venv` installation from `requirements.txt` succeeded.
- The bounded, configurable agentic data/code loop remains pending: generic column means cannot be safely associated with claims or scripts without explicit metric semantics.
- OpenAI uses the v1+ client API. Model IDs must be configured explicitly with `LLM_MODEL` and `EMBEDDING_MODEL`; Anthropic embeddings use a documented local hashed bag-of-words fallback.
- `.env` is ignored by Git. Never put API keys in tracked files.

## Core Architecture

- **Pipeline** (`reviewer_ai/core/pipeline.py`): Orchestrates 6 phases — ingest → claims → textual verification → code/data verification → dossier writing → collection summary
- **Ingest** (`reviewer_ai/ingest/`): PDF text/tables/figures (pdfplumber), CSV/XLSX data (pandas), code files (.py/.R/.ipynb); `.rda`/`.Rd` auto-classified as `not_runnable`
- **Verification** (`reviewer_ai/verification/`): Claim extraction (LLM JSONL), textual evidence matching (embeddings + LLM re-ranking), sandbox code execution (30s subprocess timeout)
- **Output** (`reviewer_ai/output/`): Per-paper Markdown + JSON dossiers; aggregated collection summary Markdown + JSON
- **Contracts** (`src/ai_reviewer/contracts.py`): Canonical Pydantic schema for dossiers, collection summaries, evidence, gaps, and recommendations; writers validate before saving.
- **Citations** (`reviewer_ai/core/citations.py`): Format `[paper_id | pág. X, sección Y, Figura/Tabla Z]` or `[paper_id | archivo:línea]`. Every `Verdict` and `Evidence` carries this citation.

## Adversarial TDD Workflow (current build order)

Build order is deliberate: contracts and hostile tests come **before** implementation.

1. `src/ai_reviewer/contracts.py` - Pydantic contracts (implemented and hardened).
2. `tests/test_contracts.py` - must stay green; pins citation regex, 150-word limits, evidence/gap coherence.
3. `tests/test_contract_hardening.py` - 63 regressions for bypasses found by `red-team-breaker`; must stay green.
4. `tests/test_red_team.py` - 11 hostile tests (was `tdd_red`; the marker was removed once they passed — never re-add it to a passing test).
5. `src/ai_reviewer/validation.py` - **done**: `audit_paper_sources`, `parse_data_table`, `run_sandboxed`, `assess_claim`, `sanitize_llm_verdict`, `compare_reported_vs_recomputed`, `split_reporting_gaps`, `summarize_verdicts`.

| Subagent | Scope | Cannot touch |
|----------|-------|--------------|
| `test-builder` | `tests/**` | `src/**` |
| `red-team-breaker` | `tests/fixtures/**` | `src/**`, `tests/*.py` |

Both are declared in `opencode.json` (`mode: subagent`) and can be launched by name. Fixtures live in `tests/fixtures/hostile/`; PDFs are generated by `python3 tests/fixtures/build_pdfs.py`.

Green gate before any commit/PR: `python3 -m pytest -m "not tdd_red" -q`. Do not "fix" red tests by weakening assertions, deleting fixtures, or marking them `xfail`.

## Key Commands

```bash
# 1. Install deps
python3 -m pip install -r requirements.txt

# 2. Configure .env (REQUIRED before running)
#    Copy example and set your API key
copy .env.example .env
#    Then set LLM_PROVIDER, LLM_MODEL, OPENAI_API_KEY, and embedding settings.

# 3. Run the review pipeline
python3 reviewer_ai/cli/main.py review AI_Robotix_Hackathon_Papers --output outputs

# 4. Review outputs
#    outputs/dossiers/<paper_id>.md + .json  (one per paper)
#    outputs/summary/collection_summary.md + .json  (aggregated)
#    outputs/logs/  (JSONL run logs, if enabled)
```

## Agent Gotchas & Constraints

| Topic | Detail |
|-------|--------|
| **Use `python3 -m pytest`, not bare `pytest`** | The Python `Scripts/` dir is not on PATH in this environment; `pytest` may not resolve |
| **Live LLM calls need a provider key and model ID** | `LLM_MODEL` must match the selected provider; configure `EMBEDDING_MODEL` for OpenAI/Google embeddings |
| **`.rda`/`.Rd` files are not errors** | Paper 04 has Bioconductor R data docs; system marks them `not_runnable` with reason — do not attempt to execute |
| **Sandbox timeout is 30s** | `reviewer_ai/config.SETTINGS.SANDBOX_TIMEOUT`; scripts exceeding this are `not_runnable` |
| **Multi-provider LLM config** | `.env` keys: `LLM_PROVIDER` (openai/anthropic/google), `LLM_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL` |
| **Output is dual format** | Every paper gets `outputs/dossiers/<id>.md` (human) + `.json` (structured for `collection_summary.py`/`validation`) |
| **Claims may be 0 without API key** | Phase 2 (claim extraction) fails gracefully; dossiers will show 0 claims until API is configured |
| **Pipeline is idempotent** | Re-running overwrites existing outputs; safe to re-run after fixing config |
| **CLI cache defaults to on** | `LLM_CACHE=on` unless `--no-cache`; the CLI restores the previous env value after the run. Tests must not leak `LLM_CACHE` between cases |
| **Manual claims must be literal** | `--claims-file` entries are validated; a positive data verdict still needs the claim quote to exist in the paper text, otherwise the dossier downgrades it |
| **Regenerate examples after output changes** | `python3 examples/scripts/export_examples.py` copies `outputs*/dossiers` + `summary` into `examples/` |

## File Finder Quick Reference

| Need | Find |
|------|------|
| Pydantic contracts (ClaimVerdict, Evidence, ReportingGap, PaperDossier, CollectionSummary) | `src/ai_reviewer/contracts.py` |
| TDD behaviour stubs (red until implemented) | `src/ai_reviewer/validation.py` |
| Contract tests (green) | `tests/test_contracts.py` |
| Hostile tests (red) | `tests/test_red_team.py` |
| Hostile fixtures + PDF generator | `tests/fixtures/hostile/`, `tests/fixtures/build_pdfs.py` |
| Main entrypoint (legacy) | `reviewer_ai/cli/main.py` — `reviewer-ai review <dir>` |
| Config & env vars | `reviewer_ai/config.py` — loads `.env` from project root |
| Dataclasses (Claim, Verdict, Paper, Summary) | `reviewer_ai/core/models.py` |
| Citation generator/parser | `reviewer_ai/core/citations.py` — `format_citation()`, `parse_citation()` |
| PDF text/tables/figures | `reviewer_ai/ingest/pdf_parser.py` — `parse_pdf()` |
| Data CSV/XLSX parsing | `reviewer_ai/ingest/data_parser.py` — `parse_data_file()` |
| Code file parsing (.py/.R/.ipynb/.rda/.Rd) | `reviewer_ai/ingest/code_parser.py` — `parse_code_file()` |
| Sandbox exec (30s timeout) | `reviewer_ai/sandbox/executor.py` — `execute_code()` |
| Claim extraction prompt | `reviewer_ai/llm/provider.py` — `PROMPT_EXTRACT_CLAIMS` |
| Tolerant LLM JSON parsing | `reviewer_ai/llm/json_utils.py` — `parse_llm_json()` |
| Disk response cache | `reviewer_ai/llm/provider.py` — `_cache_key()`/`_cache_get()`/`_cache_set()` |
| Manual claims builder | `reviewer_ai/verification/claim_extractor.py` — `build_claims_from_manual()` |
| Cache / JSON / claims tests | `tests/test_llm_cache.py`, `tests/test_llm_json_utils.py`, `tests/test_claims_file.py` |
| Examples exporter | `examples/scripts/export_examples.py` |
| Textual verifier prompt | `reviewer_ai/verification/textual_verifier.py` — `PROMPT_VERDICT` |
| Dossier writer (MD + JSON) | `reviewer_ai/output/dossier_writer.py` — `write_dossier()` |
| Collection summary writer | `reviewer_ai/output/summary_writer.py` — `write_collection_summary()` |

## What Was Hard-Earned (worth preserving)

- **PDF table extraction is fragile**: `pdfplumber` finds tables; sometimes none are detected (paper 01 had 0 tables parsed despite them existing). If claims reference tables, the textual verifier may mark them `inconclusive` — this is expected, not a bug.
- **`.rda`/`.Rd` are not bugs**: Paper 04's Bioconductor documentation files are intentionally marked `not_runnable` with reason string — do not attempt to fix or execute.
- **Model IDs must match the provider**: configure a model accepted by the selected provider; no stale model ID is silently selected.
- **Embeddings provider must match LLM**: `EMBEDDING_PROVIDER` in `.env` should match `LLM_PROVIDER` for consistency, though the system supports mixing providers.
- **Sandbox runs in temp dir**: `execute_code()` creates an isolated `tempfile.mkdtemp()` per execution. Scripts that write to relative paths may fail — use absolute paths or ensure CWD is the temp dir.

## Relevant Config Files (read-only, do not modify lightly)

- `requirements.txt` — Dependency constraints, including OpenAI SDK v1+ support
- `.env.example` — Template; copy to `.env` and fill API keys
- `AI_Robotix_Hackathon_Papers/sources.csv` — Manifest with SHA-256, URLs, material types. Useful for debugging data provenance.
