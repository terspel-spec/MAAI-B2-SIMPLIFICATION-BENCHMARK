# MAAI-B1 Simplification Benchmark

Benchmark suite for Dutch text simplification models (local and cloud-based).

## Project Structure

```
MAAI-B1-Simplification-BenchmarkV2/
├── data/
│   ├── raw/                   # Input files (.txt, .pdf, .docx, .md)
│   ├── markdown/              # Curated Markdown sources
│   ├── processed/             # Preprocessed sentence files
│   ├── vectordb/              # ChromaDB database (auto-created)
│   └── output/                # Per-document evaluation reports
├── models/                    # Local model configurations
│   ├── Modelfile_Fietje
│   └── Modelfile_Leesplank
├── scripts/
│   └── export_results.py      # Flatten reports to CSV/XLSX
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration & API keys
│   ├── ingest.py              # Data ingestion
│   ├── generator.py           # Model switching logic
│   └── evaluator.py           # Evaluation metrics
├── .env                       # API keys (not shared)
├── .gitignore                 # Git ignore rules
├── requirements.txt           # Dependencies
└── main_benchmark.py          # Main benchmark script
```

## Benchmark Objective

- Readability improvement (LiNT-II)
- Content preservation (ROUGE-L)
- Linguistic properties (NER preservation, passive voice reduction)

Supports both local (Ollama-based) and cloud-based models.

## Setup

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Configure API keys
Edit .env and add your OpenAI API key:
```
OPENAI_API_KEY=your_key_here
```

### 3) Add data
- Source docs: data/raw/ (optional, improves RAG)
- Markdown docs: data/markdown/ (optional)
- Sentence inputs: data/processed/*_sentences.txt (required)

### 4) Setup local models (optional)
If using Ollama:
```bash
ollama pull mistral
ollama pull llama2
```

## Running the Benchmark

```bash
python main_benchmark.py
```

Per-document reports are saved under data/output/<model>/<category>/.

To flatten reports into CSV/XLSX:
```bash
python scripts/export_results.py
```

## Models

### Local Models
- Fietje: Mistral-based Dutch text simplification
- Leesplank: Llama2-based accessibility-focused simplification

### Cloud Models
- GPT-5.2: OpenAI API

## Configuration

Edit src/config.py to:
- Add or modify models
- Change chunk sizes
- Configure paths

Environment variables:
- INGEST_FRESH=true to rebuild the vector DB
- MODEL_KEY=<model> to run a single model
- REQUEST_TIMEOUT=<seconds> for API timeout

## Docs

- Architecture: docs/ARCHITECTURE.md

## License

This project is released under the MIT License for academic and research purposes.

## Notes

This repository accompanies the Mini-Symposium paper for the Master Applied Artificial Intelligence (MAAI), Block 2. It was developed to compare Dutch text simplification models on readability, content preservation, and linguistic features.
