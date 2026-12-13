import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

# Allow direct execution as: python scripts/validate_corpus.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yukk_ai.corpus import inspect_corpus, validate_corpus


def main():
    parser = argparse.ArgumentParser(description="Inspect a YUKK AI training corpus.")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--minimum-bytes", type=int, default=260)
    args = parser.parse_args()

    report = inspect_corpus(args.data)
    issues = validate_corpus(report, args.minimum_bytes)
    print(json.dumps({"report": asdict(report), "issues": issues}, ensure_ascii=False, indent=2))
    raise SystemExit(1 if issues else 0)


if __name__ == "__main__":
    main()
