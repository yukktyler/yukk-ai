from evaluate_benchmark import summarize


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
