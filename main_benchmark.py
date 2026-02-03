"""Main benchmark script to run the simplification experiments"""
import os
import logging
import time
import sys
from pathlib import Path
from tqdm import tqdm

# Disable ChromaDB telemetry to avoid PostHog capture errors
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")

# Silence noisy telemetry logs
logging.getLogger("chromadb.telemetry.posthog").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("posthog").setLevel(logging.CRITICAL)

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import MODELS, OUTPUT_DIR, DATA_DIR
from src.generator import RAGGenerator
from src.ingest import ingest_data
from src.evaluator import B1Evaluator

def load_processed_sentences():
    """Load preprocessed sentences from data/processed/*.txt files."""
    processed_dir = Path(DATA_DIR).parent / "processed"
    documents = {}

    if not processed_dir.exists():
        print(f"Processed directory not found: {processed_dir}")
        return []

    for file_path in processed_dir.glob("*_sentences.txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            header = f.readline()
            if not header:
                continue
            for line in f:
                parts = line.rstrip("\n").split("\t", 3)
                if len(parts) < 4:
                    continue
                source_file, line_index, sentence_index, sentence = parts
                if source_file not in documents:
                    documents[source_file] = {
                        "source": source_file,
                        "sentences": []
                    }
                documents[source_file]["sentences"].append(sentence)

    return list(documents.values())


def extract_category(source_name):
    """Derive a category folder name from the source filename."""
    stem = Path(source_name).stem
    prefix = "".join([ch for ch in stem if ch.isalpha()])
    return prefix if prefix else "uncategorized"


def write_evaluation_report(output_path, model_key, source_name, sentence_results):
    """Write a per-document evaluation report similar to the provided format."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Loading results for: {source_name}\n\n")
        f.write(f"Total sentences: {len(sentence_results)}\n")
        f.write("Columns: ['original', 'simplified', 'final', 'original_metrics', 'simplified_metrics', 'final_metrics', 'improvement']\n\n")
        f.write("--- Calculating Evaluation Metrics ---\n\n")

        for idx, result in enumerate(sentence_results, start=1):
            f.write(f"--- Sentence {idx} ---\n")
            f.write(f"Original:   {result['original']}\n")
            f.write(f"Simplified: {result['simplified']}\n")
            f.write(f"Original Metrics:   {result['original_metrics']}\n")
            f.write(f"Simplified Metrics: {result['simplified_metrics']}\n")
            f.write(f"Improvement (lint2): {result['improvement']}\n")
            f.write(f"Final Text: {result['final_text']}\n")
            f.write(f"Final Metrics: {result['final_metrics']}\n\n")


def run_raw_letter_benchmark():
    """Run benchmark on raw input letters and output per-document reports."""
    db_file = Path(DATA_DIR).parent / "vectordb" / "chroma.sqlite3"
    ingest_fresh = os.getenv("INGEST_FRESH", "false").strip().lower() in {"1", "true", "yes"}
    if ingest_fresh or not db_file.exists():
        print("Ingesting data into vector database...")
        ingest_data(fresh=ingest_fresh)
    else:
        print("Using existing vector database. Set INGEST_FRESH=true to rebuild.")

    print("\nInitializing evaluator...")
    evaluator = B1Evaluator()

    documents = load_processed_sentences()
    if not documents:
        print("No processed sentence files found in data/processed/")
        return

    selected_model = os.getenv("MODEL_KEY", "").strip()
    model_keys = [selected_model] if selected_model else list(MODELS.keys())

    for model_key in model_keys:
        print(f"\n{'='*60}")
        print(f"Testing model: {model_key}")
        print(f"{'='*60}")

        try:
            engine = RAGGenerator(model_key)
            if engine.collection is None:
                raise RuntimeError("RAG requested but no vector database found. Run ingest.py first.")

            for doc in tqdm(documents, desc=f"Processing {model_key}", dynamic_ncols=True):
                doc_name = doc["source"]

                sentence_results = []
                sentences = [s for s in doc["sentences"] if s.strip()]

                sent_pbar = tqdm(sentences, desc=f"{model_key} sentences", leave=False, dynamic_ncols=True)
                slow_calls = 0
                error_calls = 0
                for idx, sent in enumerate(sent_pbar, start=1):
                    start_time = time.perf_counter()
                    try:
                        output = engine.generate(sent, use_rag=True)
                        simplified = output["response"]
                    except Exception as e:
                        simplified = f"ERROR: {e}"
                    duration = time.perf_counter() - start_time

                    if duration > 15:
                        slow_calls += 1
                        tqdm.write(f"Slow call ({duration:.1f}s) on sentence {idx} in {doc_name}")

                    if isinstance(simplified, str) and simplified.startswith("ERROR:"):
                        error_calls += 1
                        tqdm.write(f"Model error on sentence {idx} in {doc_name}: {simplified}")

                    if idx % 10 == 0:
                        tqdm.write(
                            f"{model_key} progress: {idx}/{len(sentences)} sentences | slow: {slow_calls} | errors: {error_calls}"
                        )

                    original_metrics = evaluator.evaluate(sent, sent)
                    simplified_metrics = evaluator.evaluate(sent, simplified)
                    original_lint = original_metrics.get("lint2")
                    simplified_lint = simplified_metrics.get("lint2")

                    if original_lint is not None and simplified_lint is not None:
                        improvement = round(original_lint - simplified_lint, 2)
                    else:
                        improvement = "N/A"

                    if improvement != "N/A" and improvement > 0:
                        final_text = simplified
                        final_metrics = simplified_metrics
                    else:
                        final_text = sent
                        final_metrics = original_metrics

                    sentence_results.append({
                        "original": sent,
                        "simplified": simplified,
                        "final_text": final_text,
                        "original_metrics": original_metrics,
                        "simplified_metrics": simplified_metrics,
                        "final_metrics": final_metrics,
                        "improvement": improvement
                    })

                output_dir = Path(OUTPUT_DIR) / model_key / extract_category(doc_name)
                os.makedirs(output_dir, exist_ok=True)
                output_filename = f"{Path(doc_name).stem}_evaluate.txt"
                output_path = output_dir / output_filename
                write_evaluation_report(output_path, model_key, doc_name, sentence_results)

        except Exception as e:
            print(f"Error with model {model_key}: {e}")
        finally:
            try:
                import gc
                del engine
                gc.collect()
            except Exception:
                pass


if __name__ == "__main__":
    run_raw_letter_benchmark()

