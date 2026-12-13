"""Run a frozen, human-authored exact-match benchmark against a checkpoint.

Input JSONL schema: {"id":"...","language":"khmer|english","prompt":"...","expected":"...","category":"..."}
The expected text must be an independently verified reference answer. This tiny
benchmark is a regression check, not a measure of general intelligence.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import ByteTokenizer


def load_cases(path):
    cases = []
    seen = set()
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
    model = YukkLanguageModel(config).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    tokenizer = ByteTokenizer()
    results = []
    for row in cases:
        prompt_ids = tokenizer.encode(row["prompt"])
        context = prompt_ids[-config.block_size:]
        input_ids = torch.tensor([context or [32]], dtype=torch.long, device=device)
        output = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=temperature)
        generated = tokenizer.decode(output[0, len(input_ids[0]):].tolist()).strip()
        expected = row["expected"].strip()
        results.append({
            "id": row["id"],
            "language": row["language"],
            "category": row["category"],
            "passed": generated == expected,
            "expected": expected,
            "generated": generated,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate YUKK AI on a fixed bilingual benchmark.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--data", default="data/benchmark.jsonl")
    parser.add_argument("--report", default="reports/benchmark.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0:
        raise SystemExit("max-new-tokens must be positive and temperature non-negative.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = load_cases(args.data)
    results = run(args.checkpoint, cases, args.max_new_tokens, args.temperature, device)
    groups = defaultdict(lambda: [0, 0])
    for item in results:
        for key in (item["language"], item["category"], "overall"):
            groups[key][0] += int(item["passed"])
            groups[key][1] += 1
    summary = {
        key: {"passed": values[0], "total": values[1],
              "accuracy": values[0] / values[1] if values[1] else 0.0}
        for key, values in sorted(groups.items())
    }
    report = {
        "checkpoint": str(args.checkpoint),
        "device": device,
        "note": "Exact-match regression benchmark only; not a general intelligence score.",
        "summary": summary,
        "results": results,
    }
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved benchmark report: {destination}")


if __name__ == "__main__":
    main()
