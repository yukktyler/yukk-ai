"""Quality and readiness audit for bilingual instruction and benchmark data.

The audit checks structure and simple hygiene. It cannot verify truth, licensing,
or whether a human reviewer actually performed a review.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from yukk_ai.instructions import load_instruction_examples


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()




_ALLOWED_REVIEW_STATUSES = {"approved", "pending", "rejected", "unspecified"}


def _validate_review_status(row: dict, line_number: int, dataset: str) -> None:
    """Reject malformed review metadata instead of silently treating it as pending."""
    status = row.get("review_status", "unspecified")
    if not isinstance(status, str) or status not in _ALLOWED_REVIEW_STATUSES:
        allowed = ", ".join(sorted(_ALLOWED_REVIEW_STATUSES))
        raise ValueError(
            f"{dataset} line {line_number}: review_status must be a string: {allowed}."
        )


def _load_benchmark(path: str | Path) -> list[dict[str, str]]:
    cases = []
    seen_ids = set()
    seen_prompts = set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid benchmark JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Benchmark line {line_number} must be an object.")
        fields = ("id", "language", "prompt", "expected", "category")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in fields):
            raise ValueError(f"Benchmark line {line_number}: required fields must be non-empty strings.")
        if row["language"] not in {"khmer", "english"}:
            raise ValueError(f"Benchmark line {line_number}: unsupported language.")
        _validate_review_status(row, line_number, "Benchmark")
        if row["id"] in seen_ids:
            raise ValueError(f"Benchmark line {line_number}: duplicate id {row['id']!r}.")
        prompt = _normalise(row["prompt"])
        if prompt in seen_prompts:
            raise ValueError(f"Benchmark line {line_number}: duplicate prompt.")
        seen_ids.add(row["id"])
        seen_prompts.add(prompt)
        cases.append(row)
    if not cases:
        raise ValueError("Benchmark file contains no cases.")
    return cases


def _has_review_evidence(row: dict) -> bool:
    """Require a named reviewer and a parseable ISO-8601 review timestamp."""
    reviewer = row.get("reviewer")
    reviewed_at = row.get("reviewed_at")
    if not isinstance(reviewer, str) or not reviewer.strip():
        return False
    if not isinstance(reviewed_at, str) or not reviewed_at.strip():
        return False
    try:
        parsed = datetime.fromisoformat(reviewed_at.strip().replace("Z", "+00:00"))
    except ValueError:
        return False
    # Require an unambiguous full timestamp; date-only and timezone-naive
    # values are not sufficient review evidence for a reproducible audit.
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def audit_dataset(
    instruction_path: str | Path,
    benchmark_path: str | Path,
    min_instruction_per_language: int = 20,
    min_benchmark_per_language: int = 10,
    min_benchmark_categories: int = 4,
) -> dict:
    """Return a deterministic audit; structural errors raise ValueError."""
    instructions = load_instruction_examples(instruction_path)
    benchmark = _load_benchmark(benchmark_path)
    instruction_counts = Counter(row["language"] for row in instructions)
    benchmark_counts = Counter(row["language"] for row in benchmark)
    instruction_category_counts = Counter(row["category"] for row in instructions)
    instruction_language_category_counts = {
        language: Counter(row["category"] for row in instructions if row["language"] == language)
        for language in ("english", "khmer")
    }
    category_counts = Counter(row["category"] for row in benchmark)
    warnings = []

    for language in ("khmer", "english"):
        if instruction_counts[language] < min_instruction_per_language:
            warnings.append(
                f"Instruction data for {language}: {instruction_counts[language]} "
                f"examples; target is at least {min_instruction_per_language}."
            )
        if benchmark_counts[language] < min_benchmark_per_language:
            warnings.append(
                f"Benchmark data for {language}: {benchmark_counts[language]} "
                f"cases; target is at least {min_benchmark_per_language}."
            )
    if len(category_counts) < min_benchmark_categories:
        warnings.append(
            f"Benchmark has {len(category_counts)} categories; target is at least "
            f"{min_benchmark_categories}."
        )

    instruction_review_status = {}
    for line_number, line in enumerate(Path(instruction_path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            raw = json.loads(line)
            _validate_review_status(raw, line_number, "Instruction")
            instruction_review_status[raw["id"]] = raw.get("review_status")
    instruction_rows = [json.loads(line) for line in Path(instruction_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    benchmark_rows = [json.loads(line) for line in Path(benchmark_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    pending_review = sum(row.get("review_status") != "approved" for row in instruction_rows)
    instruction_missing_evidence = sum(
        row.get("review_status") == "approved" and not _has_review_evidence(row)
        for row in instruction_rows
    )
    benchmark_missing_evidence = sum(
        row.get("review_status") == "approved" and not _has_review_evidence(row)
        for row in benchmark_rows
    )
    if pending_review:
        warnings.append(
            f"{pending_review} instruction examples are not explicitly marked "
            "review_status=approved; keep them out of production training until reviewed."
        )
    if instruction_missing_evidence:
        warnings.append(
            f"{instruction_missing_evidence} approved instruction examples lack a named reviewer "
            "or a valid ISO-8601 reviewed_at timestamp."
        )
    unverified_benchmark = sum(row.get("review_status") != "approved" for row in benchmark_rows)
    if unverified_benchmark:
        warnings.append(
            f"{unverified_benchmark} benchmark cases are not explicitly marked "
            "review_status=approved; independently verify expected answers."
        )

    if benchmark_missing_evidence:
        warnings.append(
            f"{benchmark_missing_evidence} approved benchmark cases lack a named reviewer "
            "or a valid ISO-8601 reviewed_at timestamp."
        )

    enough_instructions = all(
        instruction_counts[language] >= min_instruction_per_language
        for language in ("khmer", "english")
    )
    enough_benchmark = (
        all(benchmark_counts[language] >= min_benchmark_per_language for language in ("khmer", "english"))
        and len(category_counts) >= min_benchmark_categories
    )
    return {
        "status": "needs_review" if warnings else "meets_configured_thresholds",
        "training_ready": enough_instructions and pending_review == 0 and instruction_missing_evidence == 0,
        "benchmark_ready": enough_benchmark and unverified_benchmark == 0 and benchmark_missing_evidence == 0,
        "instruction_examples": len(instructions),
        "instruction_by_language": {key: instruction_counts[key] for key in ("english", "khmer")},
        "instruction_by_category": dict(sorted(instruction_category_counts.items())),
        "instruction_by_language_and_category": {
            language: dict(sorted(counts.items()))
            for language, counts in instruction_language_category_counts.items()
        },
        "instruction_category_coverage_by_language": {
            language: len(counts)
            for language, counts in instruction_language_category_counts.items()
        },
        "benchmark_cases": len(benchmark),
        "benchmark_by_language": {key: benchmark_counts[key] for key in ("english", "khmer")},
        "benchmark_by_category": dict(sorted(category_counts.items())),
        "pending_instruction_reviews": pending_review,
        "instruction_approved_missing_review_evidence": instruction_missing_evidence,
        "unverified_benchmark_cases": unverified_benchmark,
        "benchmark_approved_missing_review_evidence": benchmark_missing_evidence,
        "thresholds": {
            "min_instruction_per_language": min_instruction_per_language,
            "min_benchmark_per_language": min_benchmark_per_language,
            "min_benchmark_categories": min_benchmark_categories,
        },
        "warnings": warnings,
        "limitations": [
            "This audit checks declared metadata and basic dataset hygiene only.",
            "It cannot verify factual correctness, source permissions, or human review.",
            "A passing audit is not evidence of model capability or general intelligence.",
        ],
    }
