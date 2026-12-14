import argparse
import json
from pathlib import Path

from yukk_ai.tokenizer_comparison import compare_tokenizers


def main():
    parser = argparse.ArgumentParser(
        description="Compare Unicode codepoint v3 and experimental BPE on held-out text."
    )
    parser.add_argument("--train-text", required=True, help="Training-split text used to fit vocabularies.")
    parser.add_argument("--evaluation-text", required=True, help="Held-out text used only for measurement.")
    parser.add_argument("--bpe-vocab-size", type=int, default=512)
    parser.add_argument("--report", default="")
    args = parser.parse_args()
    train_path, evaluation_path = Path(args.train_text), Path(args.evaluation_text)
    if not train_path.is_file() or not evaluation_path.is_file():
        raise SystemExit("Both --train-text and --evaluation-text must point to existing files.")
    report = compare_tokenizers(
        train_path.read_text(encoding="utf-8"),
        evaluation_path.read_text(encoding="utf-8"),
        args.bpe_vocab_size,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\\n", encoding="utf-8")
        print(f"Saved tokenizer comparison: {destination}")


if __name__ == "__main__":
    main()
