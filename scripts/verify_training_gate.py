"""Fail closed unless data is reviewed and the held-out benchmark has no overlap flags."""
import argparse
import json
from pathlib import Path

from yukk_ai.benchmark_leakage import audit_benchmark_leakage
from yukk_ai.data_quality import audit_dataset


def verify_training_readiness(instructions, benchmark):
    data_report = audit_dataset(instructions, benchmark, 20, 10, 4)
    overlap_report = audit_benchmark_leakage(instructions, benchmark)
    blockers = []
    if not data_report.get("training_ready"):
        blockers.append("Training examples do not meet review/count requirements.")
    if not data_report.get("benchmark_ready"):
        blockers.append("Benchmark examples do not meet review/count requirements.")
    if overlap_report["candidate_pair_count"]:
        blockers.append(
            f"{overlap_report['candidate_pair_count']} possible benchmark/SFT overlap pairs "
            "need human review. Replace genuinely overlapping benchmark cases or document "
            "why each flagged pair is independent, then rerun the audit."
        )
    return data_report, overlap_report, blockers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instructions", default="data/instructions.jsonl")
    parser.add_argument("--benchmark", default="data/benchmark.jsonl")
    parser.add_argument("--report", default="reports/data_quality.json")
    parser.add_argument("--overlap-report", default="reports/benchmark_leakage.json")
    args = parser.parse_args()

    data_report, overlap_report, blockers = verify_training_readiness(
        args.instructions, args.benchmark
    )
    for path, report in (
        (args.report, data_report),
        (args.overlap_report, overlap_report),
    ):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps({"data_quality": data_report, "benchmark_overlap": overlap_report}, ensure_ascii=False, indent=2))
    if blockers:
        raise SystemExit("Training blocked:\n- " + "\n- ".join(blockers))
    print("Training gate passed: review metadata and benchmark-independence checks passed.")


if __name__ == "__main__":
    main()
