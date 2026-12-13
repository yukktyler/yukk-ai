import argparse
import json
from pathlib import Path

from yukk_ai.benchmark_leakage import audit_benchmark_leakage


def main():
    parser = argparse.ArgumentParser(
        description="Flag possible overlap between held-out benchmark and SFT data."
    )
    parser.add_argument("--instructions", default="data/instructions.jsonl")
    parser.add_argument("--benchmark", default="data/benchmark.jsonl")
    parser.add_argument("--report", default="reports/benchmark_leakage.json")
    parser.add_argument("--prompt-threshold", type=float, default=0.35)
    parser.add_argument("--answer-threshold", type=float, default=0.80)
    args = parser.parse_args()
    report = audit_benchmark_leakage(
        args.instructions,
        args.benchmark,
        args.prompt_threshold,
        args.answer_threshold,
    )
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved benchmark overlap report: {destination}")


if __name__ == "__main__":
    main()
