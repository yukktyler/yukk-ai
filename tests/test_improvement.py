import json

import pytest

from yukk_ai.evaluation import EvalResult, candidate_is_better, summarize
from yukk_ai.improvement import create_proposal, save_proposal


def test_summarize_results_by_category():
    summary = summarize([
        EvalResult("a", True, "khmer"),
        EvalResult("b", False, "khmer"),
        EvalResult("c", True, "coding"),
    ])
    assert summary.total == 3
    assert summary.passed == 2
    assert summary.accuracy == pytest.approx(2 / 3)
    assert summary.by_category == {"coding": (1, 1), "khmer": (1, 2)}


def test_candidate_requires_measurable_gain():
    baseline = summarize([EvalResult("a", True), EvalResult("b", False)])
    same = summarize([EvalResult("a", True), EvalResult("b", False)])
    better = summarize([EvalResult("a", True), EvalResult("b", True)])
    worse = summarize([EvalResult("a", False), EvalResult("b", False)])
    assert not candidate_is_better(baseline, same)
    assert candidate_is_better(baseline, better)
    assert not candidate_is_better(baseline, worse)


def test_candidate_rejects_different_test_set_sizes():
    baseline = summarize([EvalResult("a", True)])
    candidate = summarize([EvalResult("a", True), EvalResult("b", True)])
    assert not candidate_is_better(baseline, candidate)


def test_proposal_requires_human_review_and_saves(tmp_path):
    proposal = create_proposal(
        title="Improve Khmer spelling",
        hypothesis="A curated spelling set may reduce common errors.",
        evidence="Three held-out Khmer tests failed.",
        proposed_change="Add licensed examples to a training experiment.",
        evaluation_plan="Compare baseline and candidate on frozen Khmer tests.",
    )
    assert proposal.status == "pending_human_review"
    output = save_proposal(proposal, tmp_path / "proposal.json")
    stored = json.loads(output.read_text(encoding="utf-8"))
    assert stored["status"] == "pending_human_review"


def test_proposal_rejects_empty_fields():
    with pytest.raises(ValueError):
        create_proposal(
            title="",
            hypothesis="hypothesis",
            evidence="evidence",
            proposed_change="change",
            evaluation_plan="plan",
        )
