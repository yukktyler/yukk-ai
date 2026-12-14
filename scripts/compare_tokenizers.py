import argparse
import json
from pathlib import Path

from yukk_ai.tokenizer_comparison import compare_tokenizers


def read_text(path: str, label: str) -> str:
    if not path:
        return ""
    source = Path(path)
    if not source.is_file():
        raise SystemExit(f"{label} file does not exist: {source}")
    return source.read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Compare Unicode codepoint v3 and experimental BPE on held-out text."
    )
    parser.add_argument("--train-text", required=True, help="Training-split text used to fit vocabularies.")
    parser.add_argument("--evaluation-text", required=True, help="Combined held-out text used for overall measurement.")
    parser.add_argument("--evaluation-khmer", default="", help="Optional Khmer-only held-out text.")
    parser.add_argument("--evaluation-english", default="", help="Optional English-only held-out text.")
    parser.add_argument("--bpe-vocab-size", type=int, default=512)
    parser.add_argument("--report", default="")
    args = parser.parse_args()
    training_text = read_text(args.train_text, "Training")
    evaluation_text = read_text(args.evaluation_text, "Evaluation")
    language_evaluations = {}
    if args.evaluation_khmer:
        language_evaluations["khmer"] = read_text(args.evaluation_khmer, "Khmer evaluation")
    if args.evaluation_english:
        language_evaluations["english"] = read_text(args.evaluation_english, "English evaluation")
    report = compare_tokenizers(
        training_text,
        evaluation_text,
        args.bpe_vocab_size,
        language_evaluations=language_evaluations,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved tokenizer comparison: {destination}")


if __name__ == "__main__":
    main()
