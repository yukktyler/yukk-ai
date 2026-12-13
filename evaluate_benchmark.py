"""Run a frozen exact-match benchmark using the tokenizer saved with a checkpoint."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import UnicodeTokenizer


def load_cases(path):
    cases, seen = [], set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = ("id", "language", "prompt", "expected", "category")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError(f"Line {line_no}: required fields must be non-empty strings.")
        if row["language"] not in {"khmer", "english"}:
            raise ValueError(f"Line {line_no}: language must be khmer or english.")
        if row["id"] in seen:
            raise ValueError(f"Line {line_no}: duplicate benchmark id {row['id']!r}.")
        seen.add(row["id"])
        cases.append(row)
    if not cases:
        raise ValueError("Benchmark file contains no cases.")
    return cases


@torch.no_grad()
def run(checkpoint, cases, max_new_tokens, temperature, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(saved["config"])
    if "tokenizer" not in saved:
        raise ValueError("Checkpoint has no Unicode tokenizer; it is a legacy byte-token model.")
    tokenizer = UnicodeTokenizer.from_dict(saved["tokenizer"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint tokenizer vocabulary does not match model config.")
    model = YukkLanguageModel(config).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    results = []
    for row in cases:
        prompt = f"### Instruction ({row['language']})\n{row['prompt']}\n### Response\n"
        prompt_ids = tokenizer.encode(prompt)[-config.block_size:]
        input_ids = torch.tensor([prompt_ids or [32]], dtype=torch.long, device=device)
        output = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=temperature,
                                eos_id=tokenizer.eos_id)
        generated = tokenizer.decode(output[0, len(input_ids[0]):].tolist()).strip()
        expected = row["expected"].strip()
        results.append({"id": row["id"], "language": row["language"], "category": row["category"],
                        "passed": generated == expected, "expected": expected, "generated": generated})
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate YUKK AI on a fixed bilingual benchmark.")
    parser.add_argument("--checkpoint", default="checkpoints/yukk_sft_best.pt")
    parser.add_argument("--data", default="data/benchmark.jsonl")
    parser.add_argument("--report", default="reports/benchmark.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0:
        raise SystemExit("max-new-tokens must be positive and temperature non-negative.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = run(args.checkpoint, load_cases(args.data), args.max_new_tokens, args.temperature, device)
    groups = defaultdict(lambda: [0, 0])
    for item in results:
        for key in (item["language"], item["category"], "overall"):
            groups[key][0] += int(item["passed"])
            groups[key][1] += 1
    summary = {key: {"passed": values[0], "total": values[1],
                     "accuracy": values[0] / values[1] if values[1] else 0.0}
               for key, values in sorted(groups.items())}
    report = {"checkpoint": str(args.checkpoint), "device": device,
              "note": "Exact-match regression benchmark only; not a general intelligence score.",
              "summary": summary, "results": results}
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved benchmark report: {destination}")


if __name__ == "__main__":
    main()
