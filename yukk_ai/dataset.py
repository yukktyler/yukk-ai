"""Prepare bilingual corpora with provenance checks and document-level splits."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any


SUPPORTED_LANGUAGES = {"khmer", "english"}


@dataclass(frozen=True)
class PreparedDocument:
    path: str
    language: str
    text: str
    sha256: str
    source: str
    license: str


def _read_manifest(manifest_path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON manifest: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("documents"), list):
        raise ValueError("Manifest must contain a 'documents' array.")
    return manifest


def load_documents(manifest_path: str | Path) -> list[PreparedDocument]:
    manifest_file = Path(manifest_path).resolve()
    manifest = _read_manifest(manifest_file)
    root = manifest_file.parent.parent
    documents: list[PreparedDocument] = []
    seen_hashes: set[str] = set()

    for index, item in enumerate(manifest["documents"]):
        if not isinstance(item, dict):
            raise ValueError(f"documents[{index}] must be an object.")
        required = ("path", "language", "license", "source", "permission_confirmed")
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"documents[{index}] missing fields: {', '.join(missing)}")
        if not isinstance(item["language"], str) or item["language"] not in SUPPORTED_LANGUAGES:
            raise ValueError(f"documents[{index}] language must be khmer or english.")
        if not isinstance(item["path"], str) or not item["path"].strip():
            raise ValueError(f"documents[{index}] path must be a non-empty string.")
        if not isinstance(item["license"], str) or not isinstance(item["source"], str):
            raise ValueError(f"documents[{index}] license and source must be strings.")
        if item["permission_confirmed"] is not True:
            raise ValueError(
                f"Permission must be explicitly confirmed for documents[{index}]."
            )
        metadata = (item["license"].strip(), item["source"].strip())
        placeholders = {"none", "null", "todo", "tbd", "replace_with_verified_license_or_permission_basis"}
        if any(not value or value.lower() in placeholders for value in metadata):
            raise ValueError(f"documents[{index}] needs real, non-placeholder license and source metadata.")
        relative = Path(str(item["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe dataset path: {relative}")
        source_path = (root / relative).resolve()
        if not source_path.is_relative_to(root):
            raise ValueError(f"Dataset path escapes repository: {relative}")
        if not source_path.is_file():
            raise ValueError(f"Dataset file not found: {relative}")
        raw = source_path.read_bytes()
        try:
            text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{relative} is not valid UTF-8.") from exc
        if not text:
            raise ValueError(f"{relative} is empty.")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        documents.append(
            PreparedDocument(
                path=str(relative),
                language=item["language"],
                text=text,
                sha256=digest,
                source=str(item["source"]),
                license=str(item["license"]),
            )
        )

    if not documents:
        raise ValueError("No usable documents found in the manifest.")
    return documents


def _source_group_key(source: str) -> str:
    return re.sub(r"\s+", " ", source).strip().casefold()


def split_documents(
    documents: list[PreparedDocument], validation_ratio: float = 0.1, seed: int = 42
) -> tuple[list[PreparedDocument], list[PreparedDocument]]:
    """Split globally by source group while keeping both languages in both splits."""
    if not 0.05 <= validation_ratio <= 0.4:
        raise ValueError("validation_ratio must be between 0.05 and 0.4.")
    if not documents:
        raise ValueError("Cannot split an empty document list.")

    language_bits = {"khmer": 1, "english": 2}
    groups_by_source: dict[str, list[PreparedDocument]] = {}
    for document in documents:
        if document.language not in language_bits:
            raise ValueError(f"Unsupported document language: {document.language}")
        source_key = _source_group_key(document.source)
        if not source_key:
            raise ValueError(f"Every {document.language} document needs a non-empty source group.")
        groups_by_source.setdefault(source_key, []).append(document)

    groups = list(groups_by_source.values())
    if len(groups) < 2:
        raise ValueError(
            f"Need at least 2 distinct global source groups for a leakage-safe split; found {len(groups)}."
        )
    all_languages = {document.language for document in documents}
    if all_languages != set(language_bits):
        missing = sorted(set(language_bits) - all_languages)
        raise ValueError(f"Both Khmer and English documents are required; missing: {', '.join(missing)}.")

    rng = random.Random(seed)
    rng.shuffle(groups)
    group_masks = [
        sum(language_bits[language] for language in {doc.language for doc in group})
        for group in groups
    ]
    target_count = max(1, round(len(documents) * validation_ratio))

    # State maps (document count, language bitmask) to one deterministic source subset.
    reachable: dict[tuple[int, int], tuple[int, ...]] = {(0, 0): ()}
    for group_index, group in enumerate(groups):
        mask = group_masks[group_index]
        for (count, language_mask), selected in list(reachable.items()):
            state = (count + len(group), language_mask | mask)
            if state not in reachable:
                reachable[state] = selected + (group_index,)

    candidates = []
    for (count, validation_mask), selected in reachable.items():
        if not selected or count >= len(documents) or validation_mask != 3:
            continue
        train_mask = 0
        selected_set = set(selected)
        for index, mask in enumerate(group_masks):
            if index not in selected_set:
                train_mask |= mask
        if train_mask == 3:
            candidates.append((count, selected))
    if not candidates:
        raise ValueError(
            "Cannot create source-isolated train and validation splits with both Khmer and English; "
            "add more independent source groups covering both languages."
        )

    validation_count, selected_groups = min(
        candidates, key=lambda item: (abs(item[0] - target_count), item[0])
    )
    validation_indices = set(selected_groups)
    train = [
        document
        for index, group in enumerate(groups)
        if index not in validation_indices
        for document in group
    ]
    validation = [
        document
        for index, group in enumerate(groups)
        if index in validation_indices
        for document in group
    ]
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def _write_split(documents: list[PreparedDocument], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n\n".join(doc.text for doc in documents).strip() + "\n"
    path.write_text(content, encoding="utf-8")


def _write_language_splits(
    documents: list[PreparedDocument], output_dir: Path, split_name: str
) -> None:
    for language in sorted(SUPPORTED_LANGUAGES):
        selected = [document for document in documents if document.language == language]
        if not selected:
            raise ValueError(f"No {language} documents found in {split_name} split.")
        _write_split(selected, output_dir / f"{split_name}-{language}.txt")


def prepare_dataset(
    manifest_path: str | Path,
    output_dir: str | Path,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    documents = load_documents(manifest_path)
    train_docs, validation_docs = split_documents(documents, validation_ratio, seed)
    destination = Path(output_dir)
    _write_split(train_docs, destination / "train.txt")
    _write_split(validation_docs, destination / "validation.txt")
    _write_language_splits(train_docs, destination, "train")
    _write_language_splits(validation_docs, destination, "validation")

    def describe(items: list[PreparedDocument]) -> dict[str, Any]:
        return {
            "documents": len(items),
            "source_groups": len({_source_group_key(item.source) for item in items}),
            "utf8_bytes": sum(len(item.text.encode("utf-8")) for item in items),
            "by_language": {
                language: sum(item.language == language for item in items)
                for language in sorted(SUPPORTED_LANGUAGES)
            },
            "sources": [
                {
                    "path": item.path,
                    "language": item.language,
                    "license": item.license,
                    "source": item.source,
                    "sha256": item.sha256,
                }
                for item in items
            ],
        }

    report = {
        "seed": seed,
        "requested_validation_ratio": validation_ratio,
        "actual_validation_ratio": len(validation_docs) / len(documents),
        "split_method": "global_source_group",
        "source_group_overlap_count": len(
            {_source_group_key(item.source) for item in train_docs}
            & {_source_group_key(item.source) for item in validation_docs}
        ),
        "train": describe(train_docs),
        "validation": describe(validation_docs),
        "warning": (
            "This report verifies declared metadata and file handling, not the legal "
            "accuracy of a license claim or the factual quality of the text."
        ),
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
