"""Safe intake and append-only merge for pending bilingual instruction drafts."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from yukk_ai.draft_quality import audit_instruction_drafts, _read_jsonl


def collect_pending_drafts(
    incoming_path: str | Path,
    output_path: str | Path,
    approved_path: str | Path = "data/instructions.jsonl",
    benchmark_path: str | Path = "data/benchmark.jsonl",
) -> dict:
    """Validate incoming rows and atomically append them to a separate pending file.

    This function never changes approved training data or the benchmark.
    """
    incoming = Path(incoming_path).resolve()
    output = Path(output_path).resolve()
    approved = Path(approved_path).resolve()
    benchmark = Path(benchmark_path).resolve()

    if incoming == output:
        raise ValueError("Incoming file and output file must be different.")
    if output in {approved, benchmark}:
        raise ValueError("Draft output cannot be the approved training or benchmark file.")
    if not incoming.is_file():
        raise FileNotFoundError(f"Incoming draft file not found: {incoming}")

    new_rows = _read_jsonl(incoming)
    existing_rows = _read_jsonl(output) if output.exists() else []
    combined = existing_rows + new_rows
    output.parent.mkdir(parents=True, exist_ok=True)

    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output.parent,
        prefix=f".{output.name}.", suffix=".tmp", delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            for row in combined:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report = audit_instruction_drafts(temp_path, approved, benchmark)
        os.replace(temp_path, output)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    report["draft_file"] = str(output)
    report["incoming_count"] = len(new_rows)
    report["existing_count"] = len(existing_rows)
    report["added_count"] = len(new_rows)
    report["training_eligible"] = False
    return report
