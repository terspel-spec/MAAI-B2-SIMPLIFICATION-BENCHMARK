# MAAI-B1 Simplification Benchmark - Architecture & Implementation Guide

## Overview

This project is a benchmarking suite for evaluating Dutch text simplification models across local (Ollama-based) and cloud (OpenAI-based) implementations. It uses **Retrieval-Augmented Generation (RAG)** to enhance model outputs with relevant context from ingested documents.

### Key Components
- **Data Ingestion** → Vector Database (ChromaDB)
- **RAG Engine** → Model Switching (Local/Cloud)
- **Evaluation** → Multiple Metrics (ROUGE, LiNT-II, NER, Passive Voice)
- **Benchmarking** → Comprehensive Results Export

---

## File-by-File Breakdown

### 1. `src/config.py` ⚙️
**Purpose:** Central configuration hub for all paths, settings, and model definitions.

**Key Variables:**
- `BASE_DIR` - Root directory (automatically resolved)
- `DATA_DIR` - Path to raw input documents (`data/raw/`)
- `DB_DIR` - Path to ChromaDB vector store (`data/vectordb/`)
- `OUTPUT_DIR` - Path to results (`data/output/`)
- `CHUNK_SIZE` - 500 characters per document chunk
- `CHUNK_OVERLAP` - 50 characters overlap between chunks

**Model Configuration:**
```python
MODELS = {
    "fietje": {
        "name": "fietje2b",           # Ollama model identifier
        "type": "local",              # Local execution via Ollama
        "base_url": "http://localhost:11434/v1",  # Ollama API endpoint
        "api_key": "ollama"           # Dummy key (required by OpenAI client)
    },
    "leesplank": { ... },             # Similar structure
    "chatgpt": {
        "name": "gpt-4o-mini",        # OpenAI model
        "type": "cloud",              # Cloud API
        "base_url": None,             # Uses default OpenAI URL
        "api_key": os.getenv("OPENAI_API_KEY")  # From .env file
    }
}
```

**Dependencies:** `os`, `dotenv`

**⚠️ Logical Notes:**
- Paths are dynamically resolved using `BASE_DIR`, making the code relocatable
- Model names in config must match actual Ollama model names or OpenAI identifiers
- The `OPENAI_API_KEY` must be set in `.env` before running cloud-based benchmarks

---

### 2. `src/ingest.py` 📥
**Purpose:** Loads documents from disk, chunks them, and stores in ChromaDB.

**Workflow:**
1. **Check Input Directory** - Ensures `data/raw/` exists
2. **Initialize ChromaDB** - Creates persistent client at `DB_DIR`
3. **Load .txt Files** - Reads all `.txt` files from `data/raw/`
4. **Split into Chunks** - Uses LangChain's `RecursiveCharacterTextSplitter`
5. **Embed & Store** - ChromaDB auto-embeds chunks with default embedding function
6. **Create Metadata** - Tracks source file for each chunk

**Function:** `ingest_data()`
```python
ingest_data()  # Call this before running benchmarks
```

**Output:**
- Creates ChromaDB collection named `"rag_benchmark"`
- Chunk IDs: `{filename}_{index}` (e.g., `article.txt_0`)
- Auto-generates embeddings for semantic search

**Dependencies:** `chromadb`, `langchain_text_splitters`

**⚠️ Logical Issues:**
1. **Data Loss on Re-ingestion** - Line 19 deletes the entire collection on each run:
   ```python
   client.delete_collection("rag_benchmark")
   ```
   This means running `ingest_data()` twice will reset the database. Consider adding a flag:
   ```python
   def ingest_data(fresh=False):
       if fresh:
           try: client.delete_collection("rag_benchmark")
   ```

2. **Limited File Format Support** - Only `.txt` files are processed:
   ```python
   if filename.endswith(".txt"):
   ```
   The README mentions `.pdf` files, but no PDF parsing is implemented. To add PDF support:
   ```python
   if filename.endswith(".pdf"):
       from pypdf import PdfReader
       pdf = PdfReader(path)
       text = "".join(page.extract_text() for page in pdf.pages)
   ```

3. **Missing Error Handling** - If a file is corrupted, it will crash silently. Add:
   ```python
   try:
       with open(path, "r", encoding="utf-8") as f:
           ...
   except UnicodeDecodeError:
       print(f"⚠️ Skipping {filename} - invalid encoding")
   ```

---

### 3. `src/generator.py` 🤖
**Purpose:** Unified interface for text generation across local and cloud models using RAG.

**Class:** `RAGGenerator`

**Constructor:**
```python
generator = RAGGenerator("fietje")  # Initialize with model key
```

**Key Methods:**

#### `retrieve(query, n_results=3)`
- Queries ChromaDB for semantically similar documents
- Returns top 3 most relevant chunks concatenated with `\n\n`
- Falls back to empty string if collection doesn't exist

#### `generate(prompt, use_rag=True)`
- Accepts text prompt and optional RAG context
- Constructs system message with B1-level simplification instructions
- Returns dictionary:
  ```python
  {
      "response": "Generated simplified text...",
      "context_used": "Retrieved context or 'N/A'"
  }
  ```

**Implementation Details:**
- Uses unified `OpenAI` client for both local and cloud models
- Local models routed through Ollama's OpenAI-compatible API
- Temperature set to `0.1` for consistent, deterministic outputs
- System prompt enforces B1-level Dutch simplification

**Dependencies:** `openai`, `chromadb`

**⚠️ Logical Issues:**
1. **Silent Collection Failure** - If ChromaDB collection doesn't exist:
   ```python
   except:
       print("⚠️ Waarschuwing: ...")
       self.collection = None
   ```
   This silently degrades to non-RAG mode. Better approach:
   ```python
   if self.collection is None and use_rag:
       print("❌ ERROR: RAG requested but no vector database found!")
       raise RuntimeError("Run ingest.py first")
   ```

2. **Hardcoded System Message** - The simplification instruction is baked in:
   ```python
   system_msg = "Je bent een assistent die teksten herschrijft naar begrijpelijk Nederlands (B1 niveau)."
   ```
   For flexibility, move this to `config.py`:
   ```python
   SYSTEM_PROMPTS = {
       "fietje": "...",
       "leesplank": "...",
       "chatgpt": "..."
   }
   ```

3. **No Timeout Handling** - Cloud API calls could hang indefinitely. Add timeout:
   ```python
   response = self.client.chat.completions.create(
       ...,
       timeout=30
   )
   ```

4. **Exception Swallowing** - Generic exception handling loses error context:
   ```python
   except Exception as e:
       return {"response": f"ERROR: {str(e)}", ...}
   ```
   Better to log and let critical errors propagate:
   ```python
   except openai.APIError as e:
       logger.error(f"API Error: {e}")
       raise
   ```

---

### 4. `src/evaluator.py` 📊
**Purpose:** Evaluates simplification quality using multiple linguistic metrics.

**Class:** `B1Evaluator`

**Initialization:**
- Loads Spacy Dutch model (`nl_core_news_lg`)
- Initializes ROUGE scorer
- Handles missing Spacy model gracefully (falls back to blank tokenizer)

**Evaluation Metrics:**

#### 1. **ROUGE-L Score** (`rouge_l`)
- Measures content overlap between source and generated text
- Range: 0-1 (higher = more content preserved)
- Uses F-measure (harmonic mean of precision/recall)

#### 2. **LiNT-II Score** (`lint2`)
- Approximates Dutch readability scoring
- Based on:
  - Average sentence length
  - Percentage of long words (>6 chars)
- Formula: `-11 + (2.5 × avg_sent_len) + (0.2 × perc_long_words)`
- **Lower scores = easier to read** (B1 target)

#### 3. **NER Preservation** (`ner_preservation`)
- Percentage of named entities preserved from source to output
- Range: 0-1 (1.0 = all names/dates/places preserved)
- Critical for factual accuracy

#### 4. **Passive Voice Rate** (`passive_rate`)
- Percentage of sentences in passive voice
- Range: 0-1 (0 = all active voice, preferred for B1)
- Identifies complex sentence structures

**Dependencies:** `spacy`, `rouge_score`

**⚠️ Logical Issues:**
1. **Spacy Model Dependency** - Installation requires manual step:
   ```bash
   python -m spacy download nl_core_news_lg
   ```
   This is done but worth documenting. If missing, falls back to blank tokenizer (no linguistic analysis).

2. **LiNT-II Approximation** - Current formula is simplified:
   ```python
   score = -11 + (2.5 * avg_sent_len) + (0.2 * perc_long_words)
   ```
   Real LiNT-II is more complex (uses syllable counts, different weights). Consider using `textstat` library:
   ```python
   import textstat
   # For Dutch, use Flesch-Kincaid or adapt metrics
   ```

3. **Passive Voice Detection** - Very crude heuristic:
   ```python
   has_aux = any(t.lemma_ in ['worden', 'zijn'] for t in sent)
   has_participle = any(t.pos_ == 'VERB' and 'd' in t.tag_ for t in sent)
   ```
   This misses many edge cases. Better approach using dependency parsing:
   ```python
   # Check for nsubj + nsubjpass pattern
   passive_nsubj = any(child.dep_ == "nsubjpass" for token in sent for child in token.children)
   ```

4. **No Handling of Empty Text** - If `generated` is empty string:
   ```python
   doc_gen = self.nlp(generated)  # Creates empty doc
   ents_gen = {e.text.lower() for e in doc_gen.ents}  # Empty set
   preserved = ...  # 0 / len(ents_src) = 0
   ```
   Should validate input length first.

---

### 5. `main_benchmark.py` 🎯
**Purpose:** Orchestrates the entire benchmark workflow and produces results.

**Execution Flow:**
1. **Ingest Data** - Calls `ingest_data()` (resets database each time)
2. **Initialize Evaluator** - Loads Spacy model
3. **Loop Through Models** - Tests each model in `MODELS`
4. **Loop Through Prompts** - Generates output for each test prompt
5. **Evaluate** - Scores output with B1Evaluator
6. **Store Results** - Appends to results list
7. **Export** - Saves to `data/output/benchmark_results.csv`

**Test Prompts:**
```python
TEST_PROMPTS = [
    "Kunstmatige intelligentie is een belangrijk onderzoeksgebied...",
    "De klimaatverandering is een van de meest urgente uitdagingen...",
    "Neuroplasticiteit is het vermogen van het zenuwstelsel..."
]
```
These are Dutch sentences at higher complexity levels (suitable for simplification testing).

**Output Columns:**
| Column | Source | Description |
|--------|--------|-------------|
| `model` | config | Model key used |
| `prompt` | input | First 100 chars of original text |
| `response` | generator | First 500 chars of simplified text |
| `context` | generator | First 200 chars of RAG context |
| `rouge` | evaluator | ROUGE-L F-measure (0-1) |
| `lint2` | evaluator | LiNT-II readability score |
| `ner_score` | evaluator | NER preservation (0-1) |
| `passive` | evaluator | Passive voice rate (0-1) |

**Dependencies:** `tqdm` (for progress bars), all src modules

**⚠️ Logical Issues:**
1. **Every Run Resets Database** - Line 19:
   ```python
   ingest_data()  # Called EVERY benchmark run
   ```
   This is wasteful if you're running multiple benchmarks. Better:
   ```python
   if not os.path.exists(os.path.join(DB_DIR, "chroma.sqlite3")):
       ingest_data()
   ```

2. **Hardcoded Test Prompts** - Prompts don't come from `data/raw/`:
   ```python
   TEST_PROMPTS = [...]  # Hardcoded
   ```
   This means RAG context is only useful if these prompts happen to match document content. Better approach:
   ```python
   def load_test_prompts(source="config"):
       if source == "config":
           return TEST_PROMPTS
       elif source == "files":
           # Load first sentence from each file in data/raw/
           prompts = []
           for file in os.listdir(DATA_DIR):
               if file.endswith(".txt"):
                   with open(os.path.join(DATA_DIR, file)) as f:
                       # Extract first 1-2 sentences
                       prompts.append(...)
           return prompts
   ```

3. **Truncation Loses Information** - Results truncate at 100/200/500 chars:
   ```python
   "prompt": prompt[:100],
   "context": output["context_used"][:200] if ... else "N/A"
   ```
   This makes analysis harder. Better to save full text to separate columns or use JSON:
   ```python
   results.append({
       "model": model_key,
       "prompt_id": i,  # Reference to full prompt
       ...
   })
   # Save full texts separately
   with open("prompts.json", "w") as f:
       json.dump(TEST_PROMPTS, f)
   ```

4. **No Progress Indication Between Models** - Only shows progress within each model:
   ```python
   for prompt in tqdm(TEST_PROMPTS, desc=f"Processing {model_key}"):
   ```
   Add outer progress bar:
   ```python
   for model_key in tqdm(MODELS.keys(), desc="Testing models"):
       for prompt in tqdm(TEST_PROMPTS, desc=f"  {model_key}"):
   ```

5. **No Results Validation** - Doesn't check for NaN/None values:
   ```python
   results.append({...})  # Could have failed API calls
   ```
   Add validation:
   ```python
   if not output["response"] or output["response"].startswith("ERROR"):
       print(f"❌ Failed for {model_key}")
       continue
   ```

---

## Deployment Checklist

### Before First Run ✅
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Download Spacy model: `python -m spacy download nl_core_news_lg`
- [ ] Add OpenAI API key to `.env` file
- [ ] Place test documents in `data/raw/` (optional, but improves RAG quality)

### Starting Ollama Services 🔌
For local models:
```bash
ollama serve  # Start Ollama daemon (required in background)
# In another terminal, create models:
ollama create fietje2b -f models/Modelfile_Fietje
ollama create leesplank3b -f models/Modelfile_Leesplank
```

### Running Benchmarks 🎯
```bash
python main_benchmark.py  # Full benchmark
```

### Results Location 📊
```
data/output/benchmark_results.csv
```

---

## Recommended Fixes & Improvements

### Priority 1 (Critical)
1. **Fix data re-ingestion issue** - Add fresh parameter to `ingest_data()`
2. **Add PDF support** - Use `pypdf` to handle `.pdf` files
3. **Improve error handling** - Better messages for missing models/API keys

### Priority 2 (Important)
1. **Refactor hardcoded prompts** - Load from config or files
2. **Fix passive voice detection** - Use dependency parsing
3. **Add logging** - Replace print statements with proper logging module
4. **Save full results** - Don't truncate long texts in CSV

### Priority 3 (Nice to Have)
1. **Improve LiNT-II scoring** - Use `textstat` library
2. **Add caching** - Cache embeddings for same prompts
3. **Parallel processing** - Process models concurrently
4. **Web dashboard** - Visualize benchmark results

---

## Example Output

```csv
model,prompt,response,context,rouge,lint2,ner_score,passive
fietje,"Kunstmatige intelligentie is een belangrijk onderzoeksgebied...","AI is een belangrijk vakgebied...","Kunstmatige intelligentie (AI) is....",0.654,3.2,0.875,0.12
chatgpt,"Kunstmatige intelligentie is een belangrijk onderzoeksgebied...","Kunstmatige intelligentie (AI) is...","Kunstmatige intelligentie (AI) is....",0.712,2.1,0.95,0.08
```

---

## Troubleshooting

### ChromaDB Errors
```
sqlite3.OperationalError: database is locked
```
→ Close other Python processes; ChromaDB allows only one writer

### Ollama Connection Errors
```
HTTPConnectionError: Failed to connect to Ollama at http://localhost:11434
```
→ Run `ollama serve` in another terminal first

### Spacy Model Errors
```
OSError: [E050] Can't find model "nl_core_news_lg"
```
→ Run: `python -m spacy download nl_core_news_lg`

### OpenAI API Errors
```
openai.AuthenticationError: Invalid API key
```
→ Check `.env` file has valid `OPENAI_API_KEY`

---

## Summary

This architecture provides a **flexible, modular system** for benchmarking text simplification models. The main flow is:

**Config** → **Ingest** → **Generate** → **Evaluate** → **Export**

All components are independent and can be used separately for custom workflows.
