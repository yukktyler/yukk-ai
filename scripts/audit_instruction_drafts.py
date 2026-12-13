import argparse
import json
from pathlib import Path

from yukk_ai.draft_quality import audit_instruction_drafts


def main():
    parser = argparse.ArgumentParser(
        description="Audit pending instruction drafts; this never approves or prepares training data."
    )
    parser.add_argument("--drafts", required=True, help="Separate pending-drafts JSONL file.")
    parser.add_argument("--approved", default="data/instructions.jsonl")
    parser.add_argument("--benchmark", default="data/benchmark.jsonl")
    parser.add_argument("--report", default="reports/instruction_drafts.json")
    args = parser.parse_args()
    report = audit_instruction_drafts(args.drafts, args.approved, args.benchmark)
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved draft audit: {destination}")


if __name__ == "__main__":
    main()
