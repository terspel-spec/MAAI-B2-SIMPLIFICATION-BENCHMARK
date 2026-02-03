import ast
import re
from pathlib import Path
import pandas as pd

OUTPUT_ROOT = Path("data/output")

SENTENCE_START_RE = re.compile(r"^--- Sentence (\d+) ---$")
KEY_LINE_RE = re.compile(r"^(Original|Simplified|Final Text|Original Metrics|Simplified Metrics|Final Metrics|Improvement \(lint2\)): ?(.*)$")


def parse_metrics(text):
    if not text:
        return {}
    try:
        return ast.literal_eval(text)
    except Exception:
        return {}


def parse_report(path: Path, model: str, category: str):
    rows = []
    current = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            m = SENTENCE_START_RE.match(line)
            if m:
                if current:
                    rows.append(current)
                current = {
                    "model": model,
                    "category": category,
                    "source_file": path.name,
                    "sentence_index": int(m.group(1)),
                    "original": None,
                    "simplified": None,
                    "final_text": None,
                    "improvement_lint2": None,
                    "original_metrics": {},
                    "simplified_metrics": {},
                    "final_metrics": {},
                }
                continue

            if current is None:
                continue

            km = KEY_LINE_RE.match(line)
            if not km:
                continue

            key, value = km.group(1), km.group(2)
            if key == "Original":
                current["original"] = value
            elif key == "Simplified":
                current["simplified"] = value
            elif key == "Final Text":
                current["final_text"] = value
            elif key == "Original Metrics":
                current["original_metrics"] = parse_metrics(value)
            elif key == "Simplified Metrics":
                current["simplified_metrics"] = parse_metrics(value)
            elif key == "Final Metrics":
                current["final_metrics"] = parse_metrics(value)
            elif key == "Improvement (lint2)":
                current["improvement_lint2"] = value

    if current:
        rows.append(current)

    return rows


def normalize_rows(rows):
    normalized = []
    for row in rows:
        base = {
            "model": row["model"],
            "category": row["category"],
            "source_file": row["source_file"],
            "sentence_index": row["sentence_index"],
            "original": row["original"],
            "simplified": row["simplified"],
            "final_text": row["final_text"],
            "improvement_lint2": row["improvement_lint2"],
        }

        for prefix, metrics in (
            ("original", row["original_metrics"]),
            ("simplified", row["simplified_metrics"]),
            ("final", row["final_metrics"]),
        ):
            base[f"{prefix}_rouge_1"] = metrics.get("rouge_1")
            base[f"{prefix}_rouge_l"] = metrics.get("rouge_l")
            base[f"{prefix}_lint2"] = metrics.get("lint2")
            base[f"{prefix}_ner_preservation"] = metrics.get("ner_preservation")
            base[f"{prefix}_passive_rate"] = metrics.get("passive_rate")

        normalized.append(base)

    return normalized


def main():
    if not OUTPUT_ROOT.exists():
        print(f"No output directory found at {OUTPUT_ROOT}. Run the benchmark first.")
        return

    all_rows = []
    for model_dir in OUTPUT_ROOT.iterdir():
        if not model_dir.is_dir():
            continue
        model = model_dir.name
        for category_dir in model_dir.iterdir():
            if not category_dir.is_dir():
                continue
            category = category_dir.name
            for report in category_dir.glob("*_evaluate.txt"):
                all_rows.extend(parse_report(report, model, category))

    normalized = normalize_rows(all_rows)
    df = pd.DataFrame(normalized)

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_results_flat.csv"
    xlsx_path = output_dir / "benchmark_results_flat.xlsx"

    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)

    print(f"Wrote {len(df)} rows to {csv_path} and {xlsx_path}")


if __name__ == "__main__":
    main()
