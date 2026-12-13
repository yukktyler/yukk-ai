import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yukk_ai.dataset import prepare_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Prepare permission-checked Khmer and English text datasets."
    )
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = prepare_dataset(
        args.manifest, args.output_dir, args.validation_ratio, args.seed
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nDataset prepared. Review data/processed/dataset_report.json before training.")


if __name__ == "__main__":
    main()
