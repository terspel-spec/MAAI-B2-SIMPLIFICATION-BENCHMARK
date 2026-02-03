# MAAI-B1 Simplification Benchmark - Architecture & Implementation Guide
## Overview
This project is a benchmarking suite for evaluating Dutch text simplification models across local (Ollama-based) and cloud (OpenAI-based) implementations. It uses Retrieval-Augmented Generation (RAG) to enhance model outputs with relevant context from ingested documents.
### Key Components
- Data Ingestion -> Vector Database (ChromaDB)
- RAG Engine -> Model Switching (Local/Cloud)
- Evaluation -> Multiple Metrics (ROUGE, LiNT-II, NER, Passive Voice)
- Benchmarking -> Per-document reports and optional CSV/XLSX export
---
## File-by-File Breakdown
### 1. src/config.py
**Purpose:** Central configuration hub for all paths, settings, and model definitions.
- Defines all paths, chunking settings, and model entries in one place.
- Uses environment variables for secrets (e.g., OpenAI API key).
- Keeps model metadata for both local (Ollama) and cloud providers.
- Ensures the codebase remains relocatable via dynamic path resolution.
- Serves as the single source of truth for runtime configuration.
---
### 2. src/ingest.py
**Purpose:** Loads documents from disk, chunks them, and stores in ChromaDB.
- Scans data/raw and data/markdown for supported file types.
- Extracts text, splits into chunks, and writes embeddings to ChromaDB.
- Supports TXT, PDF, DOCX, and Markdown sources.
- Defaults to non-destructive ingestion; fresh rebuild is opt-in via INGEST_FRESH.
- Keeps source metadata to support traceability in retrieval.
---
### 3. src/generator.py
**Purpose:** Unified interface for text generation across local and cloud models using RAG.
- Provides a single interface for local and cloud model calls.
- Adds optional RAG context from ChromaDB to the system prompt.
- Uses a low temperature for deterministic outputs.
- Respects REQUEST_TIMEOUT for API calls.
- Requires a vector DB when RAG is enabled to avoid silent fallbacks.
---
### 4. src/evaluator.py
**Purpose:** Evaluates simplification quality using multiple linguistic metrics.
- Computes content overlap (ROUGE), readability (LiNT-II), NER preservation, and passive voice rate.
- Uses a Dutch SpaCy model for linguistic analysis with a safe fallback.
- Guards against empty inputs to keep metrics stable.
- Centralizes metric logic to keep evaluation consistent across models.
---
### 5. main_benchmark.py
**Purpose:** Orchestrates the benchmark workflow and produces per-document reports.
- Runs ingestion (with optional fresh rebuild) and initializes evaluation.
- Loads sentence-level inputs from data/processed.
- Iterates models (or MODEL_KEY override) and generates outputs with RAG.
- Evaluates simplified output and selects a final sentence.
- Writes per-document reports under data/output.
---
## Results Location

Per-document reports are written to:

`data/output/<model>/<category>/*_evaluate.txt`

You can flatten these reports using `scripts/export_results.py` to generate
CSV/XLSX outputs in the `data/` directory.

---
## Troubleshooting
- ChromaDB locked: ensure no other process is writing to the same DB.
- Ollama connection failure: start the Ollama server before running benchmarks.
- SpaCy model missing: install a Dutch model (nl_core_news_lg preferred).
- OpenAI authentication errors: verify OPENAI_API_KEY in .env.
---
## Summary
Config -> Ingest -> Generate -> Evaluate -> Export
All components are modular and can be used separately for custom workflows.
## Future Work
- Improved passive voice detection using dependency parsing.
- Configurable prompt sources beyond the processed sentence files.
- Improved result storage and aggregation for large-scale runs.
