"""Evaluate a frozen bilingual benchmark with exact and diagnostic text metrics."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import UnicodeTokenizer


def normalize_answer(text):
    """Normalize Unicode composition, case, and whitespace without deleting meaning."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip()


def character_f1(prediction, reference):
    """Multiset character F1; diagnostic only, not a semantic correctness score."""
    predicted = Counter(normalize_answer(prediction))
    expected = Counter(normalize_answer(reference))
    predicted_count, expected_count = sum(predicted.values()), sum(expected.values())
    if not predicted_count and not expected_count:
        return 1.0
    if not predicted_count or not expected_count:
        return 0.0
    overlap = sum((predicted & expected).values())
    precision = overlap / predicted_count
    recall = overlap / expected_count
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def load_cases(path):
    cases, seen = [], set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Line {line_no}: invalid JSON ({exc.msg} at column {exc.colno})."
            ) from exc
        required = ("id", "language", "prompt", "expected", "category")
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_no}: each benchmark row must be a JSON object.")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError(f"Line {line_no}: required fields must be non-empty strings.")
        if row["language"] not in {"khmer", "english"}:
            raise ValueError(f"Line {line_no}: language must be khmer or english.")
        review_status = row.get("review_status", "unspecified")
        allowed_statuses = {"approved", "pending", "rejected", "unspecified"}
        if not isinstance(review_status, str) or review_status not in allowed_statuses:
            raise ValueError(
                f"Line {line_no}: review_status must be a string: approved, pending, rejected, or unspecified."
            )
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
        normalized_match = normalize_answer(generated) == normalize_answer(expected)
        results.append({
            "id": row["id"], "language": row["language"], "category": row["category"],
            "review_status": row.get("review_status", "unspecified"),
            "passed": generated == expected,
            "normalized_exact_match": normalized_match,
            "character_f1": round(character_f1(generated, expected), 6),
            "empty_output": not bool(generated),
            "expected": expected, "generated": generated,
        })
    return results


def summarize(results):
    groups = defaultdict(list)
    for item in results:
        review_status = item.get("review_status", "unspecified")
        for key in (item["language"], item["category"], "review:" + review_status, "overall"):
            groups[key].append(item)
    return {
        key: {
            "passed_exact": sum(int(row["passed"]) for row in rows),
            "normalized_exact": sum(int(row["normalized_exact_match"]) for row in rows),
            "total": len(rows),
            "exact_accuracy": sum(int(row["passed"]) for row in rows) / len(rows),
            "normalized_exact_accuracy": sum(int(row["normalized_exact_match"]) for row in rows) / len(rows),
            "mean_character_f1": round(sum(row["character_f1"] for row in rows) / len(rows), 6),
            "empty_outputs": sum(int(row["empty_output"]) for row in rows),
            "empty_output_rate": sum(int(row["empty_output"]) for row in rows) / len(rows),
        }
        for key, rows in sorted(groups.items())
    }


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
    cases = load_cases(args.data)
    results = run(args.checkpoint, cases, args.max_new_tokens, args.temperature, device)
    report = {
        "checkpoint": str(args.checkpoint),
        "device": device,
        "note": "The overall metric includes every supplied case. Use review:approved for the human-approved benchmark subset; pending and unspecified cases are reported separately and must not be treated as release evidence. Exact match is the strict pass metric. Unicode-normalized exact and character F1 are diagnostics only; character overlap does not establish semantic correctness.",
        "summary": summarize(results),
        "review_status_counts": dict(Counter(row.get("review_status", "unspecified") for row in cases)),
        "results": results,
    }
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Saved benchmark report: {destination}")


if __name__ == "__main__":
    main()
