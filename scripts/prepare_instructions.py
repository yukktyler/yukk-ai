import argparse

from yukk_ai.instructions import prepare_instructions


def main():
    parser = argparse.ArgumentParser(description="Prepare approved Khmer/English instruction examples.")
    parser.add_argument("--manifest", default="data/instructions.jsonl")
    parser.add_argument("--output-dir", default="data/instructions_processed")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = prepare_instructions(args.manifest, args.output_dir, args.validation_ratio, args.seed)
    print(f"Prepared {report['train_examples']} train and {report['validation_examples']} validation examples.")
    print(f"Language coverage: train={report['train_by_language']}, validation={report['validation_by_language']}")


if __name__ == "__main__":
    main()
