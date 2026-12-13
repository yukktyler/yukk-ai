"""Validate pending dataset drafts without making them eligible for training."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from yukk_ai.instructions import CATEGORIES, LANGUAGES


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {line_number} must be a JSON object.")
        rows.append(row)
    return rows


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def audit_instruction_drafts(
    drafts_path: str | Path,
    approved_path: str | Path = "data/instructions.jsonl",
    benchmark_path: str | Path = "data/benchmark.jsonl",
) -> dict:
    """Check draft structure, provenance, pending status, and frozen-data collisions."""
    drafts = _read_jsonl(drafts_path)
    approved = _read_jsonl(approved_path)
    benchmark = _read_jsonl(benchmark_path)

    approved_ids = {str(row.get("id", "")).strip() for row in approved}
    benchmark_ids = {str(row.get("id", "")).strip() for row in benchmark}
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str, str]] = set()
    approved_pairs = {
        (str(row.get("language", "")), _normalise(str(row.get("instruction", ""))),
         _normalise(str(row.get("response", ""))))
        for row in approved
    }
    benchmark_prompts = {
        (str(row.get("language", "")), _normalise(str(row.get("prompt", ""))))
        for row in benchmark
    }
    by_language: Counter = Counter()
    by_category: Counter = Counter()

    for line_number, row in enumerate(drafts, 1):
        required = ("id", "language", "instruction", "response", "source", "license",
                    "permission_confirmed", "category", "review_status")
        missing = [field for field in required if field not in row]
        if missing:
            raise ValueError(f"Draft line {line_number}: missing fields: {', '.join(missing)}.")
        values = {field: str(row[field]).strip() for field in
                  ("id", "instruction", "response", "source", "license", "category", "review_status")}
        if any(not value or value.casefold() in {"none", "null"} for value in values.values()):
            raise ValueError(f"Draft line {line_number}: required text fields must be non-empty.")
        if row["language"] not in LANGUAGES:
            raise ValueError(f"Draft line {line_number}: language must be khmer or english.")
        if values["category"] not in CATEGORIES:
            raise ValueError(f"Draft line {line_number}: unsupported category '{values['category']}'.")
        if row["permission_confirmed"] is not True:
            raise ValueError(f"Draft line {line_number}: permission must be explicitly confirmed.")
        if values["review_status"] != "pending":
            raise ValueError(f"Draft line {line_number}: drafts must remain review_status=pending.")
        if any(key in row and str(row[key]).strip() for key in ("reviewer", "reviewed_at")):
            raise ValueError(f"Draft line {line_number}: pending drafts cannot contain approval evidence.")
        identifier = values["id"]
        if identifier in seen_ids or identifier in approved_ids or identifier in benchmark_ids:
            raise ValueError(f"Draft line {line_number}: duplicate ID '{identifier}' in draft/training/benchmark data.")
        seen_ids.add(identifier)
        pair = (row["language"], _normalise(values["instruction"]), _normalise(values["response"]))
        if pair in seen_pairs or pair in approved_pairs:
            raise ValueError(f"Draft line {line_number}: duplicate instruction/response pair.")
        seen_pairs.add(pair)
        prompt = (row["language"], _normalise(values["instruction"]))
        if prompt in benchmark_prompts:
            raise ValueError(f"Draft line {line_number}: instruction duplicates a frozen benchmark prompt.")
        by_language[row["language"]] += 1
        by_category[values["category"]] += 1

    return {
        "draft_file": str(drafts_path),
        "draft_count": len(drafts),
        "by_language": {language: by_language[language] for language in sorted(LANGUAGES)},
        "by_category": dict(sorted(by_category.items())),
        "status": "pending_only",
        "training_eligible": False,
        "limitations": [
            "This audit checks declared metadata and exact normalized collisions only.",
            "It does not verify factual correctness, legal permission, source authenticity, or human review."
        ],
    }
