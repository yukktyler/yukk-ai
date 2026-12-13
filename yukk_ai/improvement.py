"""Create reviewable improvement proposals; never self-deploy.

This module deliberately records proposals rather than executing generated
code, changing model weights, or modifying production files.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path


@dataclass(frozen=True)
class ImprovementProposal:
    title: str
    hypothesis: str
    evidence: str
    proposed_change: str
    evaluation_plan: str
    created_at: str
    status: str = "pending_human_review"


def create_proposal(
    *,
    title: str,
    hypothesis: str,
    evidence: str,
    proposed_change: str,
    evaluation_plan: str,
) -> ImprovementProposal:
    fields = [title, hypothesis, evidence, proposed_change, evaluation_plan]
    if any(not value.strip() for value in fields):
        raise ValueError("All proposal fields must be non-empty.")
    return ImprovementProposal(
        title=title.strip(),
        hypothesis=hypothesis.strip(),
        evidence=evidence.strip(),
        proposed_change=proposed_change.strip(),
        evaluation_plan=evaluation_plan.strip(),
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def save_proposal(proposal: ImprovementProposal, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(asdict(proposal), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
