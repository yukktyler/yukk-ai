"""Utilities for validating and splitting user-provided text corpora."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib


@dataclass(frozen=True)
class CorpusReport:
    path: str
    utf8_bytes: int
    characters: int
    lines: int
    nonempty_lines: int
    duplicate_nonempty_lines: int
    sha256: str


def inspect_corpus(path: str | Path) -> CorpusReport:
    source = Path(path)
    raw = source.read_bytes()
    text = raw.decode("utf-8")
    lines = text.splitlines()
    nonempty = [line.strip() for line in lines if line.strip()]
    duplicates = len(nonempty) - len(set(nonempty))
    return CorpusReport(
        path=str(source),
        utf8_bytes=len(raw),
        characters=len(text),
        lines=len(lines),
        nonempty_lines=len(nonempty),
        duplicate_nonempty_lines=duplicates,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def validate_corpus(report: CorpusReport, minimum_bytes: int = 260) -> list[str]:
    issues = []
    if report.utf8_bytes < minimum_bytes:
        issues.append(
            f"Corpus has {report.utf8_bytes} bytes; at least {minimum_bytes} are required."
        )
    if report.nonempty_lines == 0:
        issues.append("Corpus contains no non-empty lines.")
    if report.duplicate_nonempty_lines:
        issues.append(
            f"Found {report.duplicate_nonempty_lines} duplicate non-empty lines; review them."
        )
    return issues
