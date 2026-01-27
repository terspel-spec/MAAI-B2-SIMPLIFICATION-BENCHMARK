"""Main benchmark script to run the simplification experiments"""
import os
import csv
from pathlib import Path
from tqdm import tqdm
from src.config import MODELS, OUTPUT_DIR, DATA_DIR
from src.generator import RAGGenerator
from src.ingest import ingest_data
from src.evaluator import B1Evaluator

# Test prompts for benchmarking
TEST_PROMPTS = [
    "Kunstmatige intelligentie is een belangrijk onderzoeksgebied dat zich bezighoudt met het creëren van intelligente machines.",
    "De klimaatverandering is een van de meest urgente uitdagingen van onze tijd en vereist wereldwijde samenwerking.",
    "Neuroplasticiteit is het vermogen van het zenuwstelsel om zich aan te passen en te veranderen in reactie op ervaring."
]

def run_benchmark():
    """Run the benchmark across all models"""
    
    # Ingest data first
    print("🔄 Ingesting data into vector database...")
    ingest_data()
    
    # Initialiseer de evaluator (laadt Spacy)
    print("\n⚙️ Initializing evaluator...")
    evaluator = B1Evaluator()
    
    results = []
    
    # Process each model
    for model_key in MODELS.keys():
        print(f"\n{'='*60}")
        print(f"🤖 Testing model: {model_key}")
        print(f"{'='*60}")
        
        try:
            engine = RAGGenerator(model_key)
            
            for prompt in tqdm(TEST_PROMPTS, desc=f"Processing {model_key}"):
                # Generate simplification
                output = engine.generate(prompt, use_rag=True)
                
                # Evaluate
                scores = evaluator.evaluate(source=prompt, generated=output["response"])
                
                # Store result
                results.append({
                    "model": model_key,
                    "prompt": prompt[:100],  # First 100 chars for brevity
                    "response": output["response"][:500],  # First 500 chars
                    "context": output["context_used"][:200] if output["context_used"] != "N/A" else "N/A",
                    "rouge": scores["rouge_l"],
                    "lint2": scores["lint2"],
                    "ner_score": scores["ner_preservation"],
                    "passive": scores["passive_rate"]
                })
                
        except Exception as e:
            print(f"❌ Error with model {model_key}: {e}")
            results.append({
                "model": model_key,
                "error": str(e)
            })
    
    # Save results
    save_results(results)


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
    run_benchmark()

