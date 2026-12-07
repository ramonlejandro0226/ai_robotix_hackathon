#!/usr/bin/env python3
"""Test script to verify the pipeline runs correctly."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reviewer_ai.core.pipeline import run_full_review
from reviewer_ai.config import settings

try:
    results = run_full_review(
        papers_dir=str(settings.papers_path),
        output_base=settings.output_path,
        llm_provider=settings.LLM_PROVIDER,
        llm_model=settings.LLM_MODEL,
        embedding_provider=settings.EMBEDDING_PROVIDER,
        embedding_model=settings.EMBEDDING_MODEL,
        sandbox_timeout=30,
    )
    print('Pipeline completed successfully!')
    print(f'Total papers: {results["total_papers"]}')
    print(f'Total claims: {results["total_claims"]}')
    print(f'Verified: {results["verified"]}')
    print(f'Failed: {results["failed"]}')
    print(f'Inconclusive: {results["inconclusive"]}')
    print(f'Not runnable: {results["not_runnable"]}')
except Exception as e:
    print(f'Pipeline error (expected without API keys): {type(e).__name__}: {str(e)[:300]}')