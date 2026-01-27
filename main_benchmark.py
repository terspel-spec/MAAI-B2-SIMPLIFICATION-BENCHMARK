"""Main benchmark script to run the simplification experiments"""
import os
import csv
from pathlib import Path
from tqdm import tqdm
from src.config import MODELS, OUTPUT_DIR, DATA_DIR
from src.generator import RAGGenerator
from src.ingest import ingest_data, load_document
from src.evaluator import B1Evaluator

def load_raw_letters():
    """Load raw input letters from data/raw as documents."""
    supported_extensions = (".txt", ".pdf", ".docx", ".md")
    documents = []

    if not os.path.exists(DATA_DIR):
        print(f"⚠️ Data directory not found: {DATA_DIR}")
        return documents

    for filename in os.listdir(DATA_DIR):
        if filename.lower().endswith(supported_extensions):
            file_path = os.path.join(DATA_DIR, filename)
            doc = load_document(file_path)
            if doc:
                documents.append(doc)

    return documents


def write_evaluation_report(output_path, model_key, source_name, sentence_results):
    """Write a per-document evaluation report similar to the provided format."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Loading results for: {source_name}\n\n")
        f.write(f"Total sentences: {len(sentence_results)}\n")
        f.write("Columns: ['original', 'simplified', 'final', 'original_lint', 'simplified_lint', 'final_lint', 'improvement']\n\n")
        f.write("--- Calculating Readability Scores ---\n\n")

        for idx, result in enumerate(sentence_results, start=1):
            f.write(f"--- Sentence {idx} ---\n")
            f.write(f"Original:   {result['original']}\n")
            f.write(f"Simplified: {result['simplified']}\n")
            f.write(f"Original LINT Score:   {result['original_lint']}\n")
            f.write(f"Simplified LINT Score: {result['simplified_lint']}\n")
            f.write(f"Improvement: {result['improvement']}\n")
            f.write(f"Final Text: {result['final_text']}\n")
            f.write(f"Final LINT Score: {result['final_lint']}\n\n")


def run_raw_letter_benchmark():
    """Run benchmark on raw input letters and output per-document reports."""
    print("🔄 Ingesting data into vector database...")
    ingest_data()

    print("\n⚙️ Initializing evaluator...")
    evaluator = B1Evaluator()

    documents = load_raw_letters()
    if not documents:
        print("❌ No raw input letters found in data/raw/")
        return

    for model_key in MODELS.keys():
        print(f"\n{'='*60}")
        print(f"🤖 Testing model: {model_key}")
        print(f"{'='*60}")

        try:
            engine = RAGGenerator(model_key)

            for doc in tqdm(documents, desc=f"Processing {model_key}"):
                doc_text = doc["text"]
                doc_name = doc["source"]

                sentence_results = []
                doc_obj = evaluator.nlp(doc_text)
                sentences = [sent.text.strip() for sent in doc_obj.sents if sent.text.strip()]

                for sent in sentences:
                    output = engine.generate(sent, use_rag=True)
                    simplified = output["response"]

                    original_lint = evaluator.calculate_lint2(sent)
                    simplified_lint = evaluator.calculate_lint2(simplified)

                    if original_lint is not None and simplified_lint is not None:
                        improvement = round(original_lint - simplified_lint, 2)
                    else:
                        improvement = "N/A"

                    if improvement != "N/A" and improvement > 0:
                        final_text = simplified
                        final_lint = simplified_lint
                    else:
                        final_text = sent
                        final_lint = original_lint

                    sentence_results.append({
                        "original": sent,
                        "simplified": simplified,
                        "final_text": final_text,
                        "original_lint": original_lint,
                        "simplified_lint": simplified_lint,
                        "final_lint": final_lint,
                        "improvement": improvement
                    })

                output_filename = f"{model_key}_{Path(doc_name).stem}_evaluate.txt"
                output_path = Path(OUTPUT_DIR) / output_filename
                write_evaluation_report(output_path, model_key, doc_name, sentence_results)

        except Exception as e:
            print(f"❌ Error with model {model_key}: {e}")


def save_results(results):
    """Save benchmark results to CSV"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    output_file = Path(OUTPUT_DIR) / "benchmark_results.csv"
    
    if results:
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        
        print(f"\n✅ Results saved to {output_file}")
    else:
        print("❌ No results to save")


if __name__ == "__main__":
    run_raw_letter_benchmark()

