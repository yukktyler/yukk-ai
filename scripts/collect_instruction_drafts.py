import argparse
import json

from yukk_ai.draft_collection import collect_pending_drafts


def main():
    parser = argparse.ArgumentParser(
        description="Validate and append incoming examples to a separate pending-drafts JSONL file."
    )
    parser.add_argument("--input", required=True, help="Incoming JSONL containing pending draft rows.")
    parser.add_argument("--output", default="data/instructions_drafts.jsonl")
    parser.add_argument("--approved", default="data/instructions.jsonl")
    parser.add_argument("--benchmark", default="data/benchmark.jsonl")
    args = parser.parse_args()

    report = collect_pending_drafts(args.input, args.output, args.approved, args.benchmark)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
