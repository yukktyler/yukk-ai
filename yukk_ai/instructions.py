"""Validate and prepare provenance-aware bilingual instruction datasets."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import random
from typing import Any

LANGUAGES = {"khmer", "english"}
CATEGORIES = {
    "conversation", "translation", "general_knowledge", "math_reasoning",
    "reasoning", "writing", "learning_support", "digital_literacy",
    "coding", "safety_uncertainty", "khmer_language_quality",
}


def load_instruction_examples(path: str | Path) -> list[dict[str, str]]:
    manifest = Path(path).resolve()
    root = manifest.parent.parent
    examples: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_ids: set[str] = set()
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_number} must be a JSON object.")
        required = ("id", "language", "instruction", "response", "source", "license", "permission_confirmed", "category")
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"Line {line_number} missing fields: {', '.join(missing)}")
        if not isinstance(item["language"], str) or item["language"] not in LANGUAGES:
            raise ValueError(f"Line {line_number}: language must be khmer or english.")
        if item["permission_confirmed"] is not True:
            raise ValueError(f"Line {line_number}: permission must be explicitly confirmed.")
        values = {key: str(item[key]).strip() for key in ("id", "instruction", "response", "source", "license", "category")}
        if any(not value or value.lower() in {"none", "null"} for value in values.values()):
            raise ValueError(f"Line {line_number}: id, instruction, response, source, license and category must be non-empty.")
        if values["category"] not in CATEGORIES:
            allowed = ", ".join(sorted(CATEGORIES))
            raise ValueError(
                f"Line {line_number}: unsupported category '{values['category']}'. Allowed: {allowed}."
            )
        if values["id"] in seen_ids:
            raise ValueError(f"Line {line_number}: duplicate example id '{values['id']}'.")
        seen_ids.add(values["id"])
        digest = hashlib.sha256(
            (item["language"] + "\0" + values["instruction"] + "\0" + values["response"]).encode("utf-8")
        ).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        examples.append({**values, "language": item["language"], "sha256": digest})
    if not examples:
        raise ValueError("No usable instruction examples found.")
    return examples


def split_instruction_examples(examples: list[dict[str, str]], validation_ratio: float = 0.1, seed: int = 42):
    """Split by provenance source so related examples cannot cross data partitions."""
    if not 0.05 <= validation_ratio <= 0.4:
        raise ValueError("validation_ratio must be between 0.05 and 0.4.")
    # Check example counts for both languages before source constraints so callers
    # receive the most actionable bilingual-data error first.
    language_groups = {
        language: [item for item in examples if item["language"] == language]
        for language in sorted(LANGUAGES)
    }
    for language, group in language_groups.items():
        if len(group) < 2:
            raise ValueError(
                f"Need at least 2 distinct {language} instruction examples; found {len(group)}."
            )
    for language, group in language_groups.items():
        source_count = len({item["source"] for item in group})
        if source_count < 2:
            raise ValueError(
                f"Need at least 2 distinct sources for {language} to make a source-level split; "
                f"found {source_count}."
            )

    by_source: dict[str, list[dict[str, str]]] = {}
    for item in examples:
        by_source.setdefault(item["source"], []).append(item)
    sources = sorted(by_source)
    if len(sources) < 2:
        raise ValueError("Need at least 2 distinct sources for a source-level train/validation split.")

    rng = random.Random(seed)
    target_validation_size = len(examples) * validation_ratio
    best_partition = None
    best_distance = float("inf")
    # Greedy source-group subset search. Repeated seeded orderings approximate the
    # requested row ratio while never splitting a provenance source across sets.
    for _ in range(1000):
        shuffled = sources.copy()
        rng.shuffle(shuffled)
        validation_sources: set[str] = set()
        validation_size = 0
        for source in shuffled:
            proposed_size = validation_size + len(by_source[source])
            if not validation_sources or abs(proposed_size - target_validation_size) < abs(
                validation_size - target_validation_size
            ):
                validation_sources.add(source)
                validation_size = proposed_size
        train_sources = set(sources) - validation_sources
        if not train_sources:
            continue
        train = [item for source in sorted(train_sources) for item in by_source[source]]
        validation = [item for source in sorted(validation_sources) for item in by_source[source]]
        if not all(any(item["language"] == language for item in part)
                   for language in LANGUAGES for part in (train, validation)):
            continue
        distance = abs(len(validation) - target_validation_size)
        if distance < best_distance:
            best_distance = distance
            best_partition = (train, validation)
    if best_partition is None:
        raise ValueError(
            "Could not create a source-level split containing both languages in train and validation; "
            "add more balanced provenance sources or adjust the dataset."
        )
    train, validation = best_partition
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def _require_approved_review_evidence(manifest_path: str | Path) -> None:
    """Fail closed before producing any training split from a review manifest."""
    manifest = Path(manifest_path)
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("review_status") != "approved":
            raise ValueError(
                f"Line {line_number}: training preparation requires review_status=approved."
            )
        reviewer = row.get("reviewer")
        reviewed_at = row.get("reviewed_at")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError(f"Line {line_number}: approved training data requires a named reviewer.")
        if not isinstance(reviewed_at, str) or not reviewed_at.strip():
            raise ValueError(f"Line {line_number}: approved training data requires reviewed_at evidence.")
        try:
            parsed = datetime.fromisoformat(reviewed_at.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Line {line_number}: reviewed_at must be a valid ISO-8601 timestamp.") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(
                f"Line {line_number}: reviewed_at must include a timezone (for example, a trailing Z)."
            )


def prepare_instructions(manifest_path, output_dir, validation_ratio=0.1, seed=42):
    _require_approved_review_evidence(manifest_path)
    examples = load_instruction_examples(manifest_path)
    train, validation = split_instruction_examples(examples, validation_ratio, seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("validation.jsonl", validation)):
        with (output / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "seed": seed,
        "validation_ratio": validation_ratio,
        "actual_validation_ratio": len(validation) / len(examples),
        "split_method": "source_group",
        "train_sources": sorted({x["source"] for x in train}),
        "validation_sources": sorted({x["source"] for x in validation}),
        "train_examples": len(train),
        "validation_examples": len(validation),
        "train_by_language": {lang: sum(x["language"] == lang for x in train) for lang in sorted(LANGUAGES)},
        "validation_by_language": {lang: sum(x["language"] == lang for x in validation) for lang in sorted(LANGUAGES)},
        "sources": sorted({x["source"] for x in examples}),
        "warning": "Metadata is declared by the dataset owner; this tool does not independently verify licenses or factual quality."
    }
    (output / "instruction_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
