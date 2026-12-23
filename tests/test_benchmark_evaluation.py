import json
import pytest

from evaluate_benchmark import load_cases, summarize


def result(language, status, *, passed=False, normalized=False, f1=0.0, empty=False):
    return {
        "language": language,
        "category": "translation",
        "review_status": status,
        "passed": passed,
        "normalized_exact_match": normalized,
        "character_f1": f1,
        "empty_output": empty,
    }


def test_summary_keeps_language_and_review_status_groups_separate():
    rows = [
        result("english", "approved", passed=True, normalized=True, f1=1.0),
        result("khmer", "pending", normalized=True, f1=0.5, empty=True),
        result("english", "unspecified", f1=0.25),
    ]

    report = summarize(rows)

    assert report["overall"]["total"] == 3
    assert report["overall"]["passed_exact"] == 1
    assert report["overall"]["normalized_exact"] == 2
    assert report["overall"]["empty_outputs"] == 1
    assert report["english"]["total"] == 2
    assert report["khmer"]["total"] == 1
    assert report["review:approved"]["total"] == 1
    assert report["review:pending"]["total"] == 1
    assert report["review:unspecified"]["total"] == 1
    assert report["review:pending"]["exact_accuracy"] == 0.0
    assert report["review:pending"]["normalized_exact_accuracy"] == 1.0


def test_summary_empty_input_is_empty():
    assert summarize([]) == {}


def test_load_cases_reports_malformed_json_line_number(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    path.write_text('\n\n{"id": nope}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"Line 3: invalid JSON"):
        load_cases(path)


def test_load_cases_rejects_non_object_rows_with_line_number(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    path.write_text('[]\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"Line 1: each benchmark row"):
        load_cases(path)

@pytest.mark.parametrize("status", [None, 7, [], {}, True])
def test_load_cases_rejects_non_string_review_status_with_line_number(tmp_path, status):
    path = tmp_path / "benchmark.jsonl"
    row = {
        "id": "case-1",
        "language": "khmer",
        "prompt": "សួស្តី",
        "expected": "Hello",
        "category": "translation",
        "review_status": status,
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Line 1: review_status must be a string"):
        load_cases(path)


@pytest.mark.parametrize("status", ["approved", "pending", "rejected", "unspecified"])
def test_load_cases_accepts_documented_review_statuses(tmp_path, status):
    path = tmp_path / "benchmark.jsonl"
    row = {
        "id": "case-1",
        "language": "khmer",
        "prompt": "សួស្តី",
        "expected": "Hello",
        "category": "translation",
        "review_status": status,
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    assert load_cases(path)[0]["review_status"] == status
