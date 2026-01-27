# MAAI-B1 Simplification Benchmark

A benchmark suite for comparing text simplification models (local and cloud-based).

## Project Structure

```
MAAI-B1-Simplification-BenchmarkV2/
├── data/
│   ├── raw/                   # Input files (.txt, .pdf)
│   ├── vectordb/              # ChromaDB database (auto-created)
│   └── output/                # Results (CSV/Parquet)
├── models/                    # Local model configurations
│   ├── Modelfile_Fietje
│   └── Modelfile_Leesplank
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration & API keys
│   ├── ingest.py              # Data ingestion
│   └── generator.py           # Model switching logic
├── .env                       # API keys (not shared)
├── .gitignore                 # Git ignore rules
├── requirements.txt           # Dependencies
└── main_benchmark.py          # Main benchmark script
```

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=your_key_here
```

### 3. Add Test Data
Place text files in `data/raw/`:
```bash
cp your_documents.txt data/raw/
```

### 4. Setup Local Models (Optional)
If using Ollama, install from [ollama.ai](https://ollama.ai) and run:
```bash
ollama pull mistral
ollama pull llama2
```

## Running the Benchmark

```bash
python main_benchmark.py
```

Results will be saved to `data/output/benchmark_results.csv`.

## Models

### Local Models
- **Fietje**: Mistral-based Dutch text simplification
- **Leesplank**: Llama2-based accessibility-focused simplification

### Cloud Models
- **GPT-4**: OpenAI's GPT-4 API

## Configuration

Edit `src/config.py` to:
- Add/modify models
- Change chunk sizes
- Adjust embedding models
- Configure paths

## License

MIT
