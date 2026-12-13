import argparse
import json
from pathlib import Path

from yukk_ai.data_quality import audit_dataset


def main():
    parser = argparse.ArgumentParser(description="Audit YUKK AI bilingual training and benchmark data.")
    parser.add_argument("--instructions", default="data/instructions.jsonl")
    parser.add_argument("--benchmark", default="data/benchmark.jsonl")
    parser.add_argument("--report", default="reports/data_quality.json")
    parser.add_argument("--min-instructions-per-language", type=int, default=20)
    parser.add_argument("--min-benchmark-per-language", type=int, default=10)
    parser.add_argument("--min-benchmark-categories", type=int, default=4)
    args = parser.parse_args()
    report = audit_dataset(
        args.instructions,
        args.benchmark,
        args.min_instructions_per_language,
        args.min_benchmark_per_language,
        args.min_benchmark_categories,
    )
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved data quality report: {destination}")


if __name__ == "__main__":
    main()
