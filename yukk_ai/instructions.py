"""Validate and prepare provenance-aware bilingual instruction datasets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

LANGUAGES = {"khmer", "english"}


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
        required = ("id", "language", "instruction", "response", "source", "license", "permission_confirmed")
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"Line {line_number} missing fields: {', '.join(missing)}")
        if not isinstance(item["language"], str) or item["language"] not in LANGUAGES:
            raise ValueError(f"Line {line_number}: language must be khmer or english.")
        if item["permission_confirmed"] is not True:
            raise ValueError(f"Line {line_number}: permission must be explicitly confirmed.")
        values = {key: str(item[key]).strip() for key in ("id", "instruction", "response", "source", "license")}
        if any(not value or value.lower() in {"none", "null"} for value in values.values()):
            raise ValueError(f"Line {line_number}: id, instruction, response, source and license must be non-empty.")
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
    if not 0.05 <= validation_ratio <= 0.4:
        raise ValueError("validation_ratio must be between 0.05 and 0.4.")
    train, validation = [], []
    rng = random.Random(seed)
    for language in sorted(LANGUAGES):
        group = [item for item in examples if item["language"] == language]
        if len(group) < 2:
            raise ValueError(f"Need at least 2 distinct {language} instruction examples; found {len(group)}.")
        rng.shuffle(group)
        count = min(max(1, round(len(group) * validation_ratio)), len(group) - 1)
        validation.extend(group[:count])
        train.extend(group[count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def prepare_instructions(manifest_path, output_dir, validation_ratio=0.1, seed=42):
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
        "split_method": "example_level",
        "train_examples": len(train),
        "validation_examples": len(validation),
        "train_by_language": {lang: sum(x["language"] == lang for x in train) for lang in sorted(LANGUAGES)},
        "validation_by_language": {lang: sum(x["language"] == lang for x in validation) for lang in sorted(LANGUAGES)},
        "sources": sorted({x["source"] for x in examples}),
        "warning": "Metadata is declared by the dataset owner; this tool does not independently verify licenses or factual quality."
    }
    (output / "instruction_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
