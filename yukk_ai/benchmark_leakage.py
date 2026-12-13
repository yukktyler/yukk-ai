"""Heuristic audit for possible overlap between held-out benchmark and SFT data.

Flags candidates for human review; it never removes or rejects benchmark cases.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).casefold()
    return re.sub(r"\\s+", " ", text).strip()


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\\W_]+", normalize(text), flags=re.UNICODE))


def jaccard(left: str, right: str) -> float:
    a, b = tokens(left), tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number} in {path}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number} in {path} must be a JSON object.")
        rows.append(row)
    return rows


def audit_benchmark_leakage(
    instructions_path: str | Path,
    benchmark_path: str | Path,
    prompt_similarity_threshold: float = 0.35,
    answer_similarity_threshold: float = 0.80,
) -> dict:
    """Find possible benchmark/SFT overlaps without changing either dataset."""
    instructions = read_jsonl(instructions_path)
    benchmark = read_jsonl(benchmark_path)
    if not instructions or not benchmark:
        raise ValueError("Both instruction and benchmark files must contain records.")

    candidates = []
    for case in benchmark:
        prompt = case.get("prompt", "")
        expected = case.get("expected", "")
        for example in instructions:
            reasons = []
            prompt_score = 0.0
            answer_score = 0.0

            if case.get("language") == example.get("language"):
                prompt_score = jaccard(prompt, example.get("instruction", ""))
                if normalize(prompt) == normalize(example.get("instruction", "")) and normalize(prompt):
                    reasons.append("exact_prompt")
                elif prompt_score >= prompt_similarity_threshold:
                    reasons.append("similar_prompt")

            response = example.get("response", "")
            if normalize(expected) and normalize(expected) == normalize(response):
                answer_score = 1.0
                reasons.append("exact_expected_response_in_training")
            else:
                answer_score = jaccard(expected, response)
                if len(tokens(expected)) >= 2 and answer_score >= answer_similarity_threshold:
                    reasons.append("high_expected_response_overlap")

            if reasons:
                candidates.append({
                    "benchmark_id": case.get("id"),
                    "instruction_id": example.get("id"),
                    "language": case.get("language"),
                    "prompt_jaccard": round(prompt_score, 4),
                    "expected_response_jaccard": round(answer_score, 4),
                    "reasons": reasons,
                })

    candidates.sort(key=lambda item: (
        item["benchmark_id"] or "",
        -max(item["prompt_jaccard"], item["expected_response_jaccard"]),
        item["instruction_id"] or "",
    ))
    return {
        "status": "review_recommended" if candidates else "no_overlap_flags",
        "instructions_examined": len(instructions),
        "benchmark_cases_examined": len(benchmark),
        "candidate_pair_count": len(candidates),
        "thresholds": {
            "same_language_prompt_jaccard": prompt_similarity_threshold,
            "expected_response_jaccard": answer_similarity_threshold,
        },
        "candidates": candidates,
        "limitations": [
            "These lexical heuristics can produce false positives and false negatives.",
            "Khmer word segmentation is not performed; token overlap is only a rough signal.",
            "A flagged pair is not proof of benchmark contamination.",
            "A clean report is not proof that benchmark cases are independent.",
            "This report does not alter training or benchmark files.",
        ],
    }
