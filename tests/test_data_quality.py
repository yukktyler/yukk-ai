import json

import pytest

from yukk_ai.data_quality import audit_dataset


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def instruction(identifier, language, question, answer, approved=False):
    row = {
        "id": identifier, "language": language, "instruction": question, "response": answer,
        "source": "test fixture", "license": "test-only", "permission_confirmed": True, "category": "conversation",
    }
    if approved:
        row["review_status"] = "approved"
        row["reviewer"] = "Test Reviewer"
        row["reviewed_at"] = "2026-01-01T00:00:00Z"
    return row


def benchmark(identifier, language, prompt, expected, category, approved=False):
    row = {"id": identifier, "language": language, "prompt": prompt,
           "expected": expected, "category": category}
    if approved:
        row["review_status"] = "approved"
        row["reviewer"] = "Test Reviewer"
        row["reviewed_at"] = "2026-01-01T00:00:00Z"
    return row


def test_audit_reports_bilingual_counts_and_review_gates(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        instruction("kh2", "khmer", "អរគុណ", "មិនអីទេ"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "Goodbye", "See you"),
    ])
    write_jsonl(benchmark_file, [
        benchmark("b1", "khmer", "២+២?", "៤", "math"),
        benchmark("b2", "english", "2+2?", "4", "math"),
    ])
    report = audit_dataset(instructions, benchmark_file, 2, 1, 1)
    assert report["instruction_by_language"] == {"english": 2, "khmer": 2}
    assert report["instruction_by_category"] == {"conversation": 4}
    assert report["instruction_by_language_and_category"] == {
        "english": {"conversation": 2},
        "khmer": {"conversation": 2},
    }
    assert report["instruction_category_coverage_by_language"] == {
        "english": 1, "khmer": 1
    }
    assert report["benchmark_by_language"] == {"english": 1, "khmer": 1}
    assert report["training_ready"] is False
    assert report["benchmark_ready"] is False
    assert report["pending_instruction_reviews"] == 4
    assert report["unverified_benchmark_cases"] == 2


def test_audit_ready_only_after_thresholds_and_explicit_reviews(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        instruction("kh1", "khmer", "សំណួរមួយ", "ចម្លើយមួយ", True),
        instruction("kh2", "khmer", "សំណួរពីរ", "ចម្លើយពីរ", True),
        instruction("en1", "english", "Question one", "Answer one", True),
        instruction("en2", "english", "Question two", "Answer two", True),
    ])
    write_jsonl(benchmark_file, [
        benchmark("b1", "khmer", "សំណួរ ១", "ចម្លើយ ១", "math", True),
        benchmark("b2", "english", "Question 2", "Answer 2", "math", True),
        benchmark("b3", "khmer", "សំណួរ ៣", "ចម្លើយ ៣", "translation", True),
        benchmark("b4", "english", "Question 4", "Answer 4", "translation", True),
    ])
    report = audit_dataset(instructions, benchmark_file, 2, 2, 2)
    assert report["training_ready"] is True
    assert report["benchmark_ready"] is True
    assert report["warnings"] == []


def test_benchmark_duplicate_prompt_is_rejected(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        instruction("kh2", "khmer", "អរគុណ", "មិនអីទេ"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "Thanks", "Welcome"),
    ])
    write_jsonl(benchmark_file, [
        benchmark("b1", "english", "Same prompt", "A", "general"),
        benchmark("b2", "khmer", "  SAME   PROMPT ", "B", "general"),
    ])
    with pytest.raises(ValueError, match="duplicate prompt"):
        audit_dataset(instructions, benchmark_file)


def test_audit_does_not_claim_truth_or_permission_verification(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        instruction("kh2", "khmer", "អរគុណ", "មិនអីទេ"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "Thanks", "Welcome"),
    ])
    write_jsonl(benchmark_file, [
        benchmark("b1", "english", "Prompt one", "Answer one", "general"),
    ])
    report = audit_dataset(instructions, benchmark_file, 2, 1, 1)
    assert any("cannot verify factual correctness" in item for item in report["limitations"])


def test_approved_rows_require_reviewer_and_valid_timestamp(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    instruction_rows = [
        instruction("kh1", "khmer", "សំណួរមួយ", "ចម្លើយមួយ", True),
        instruction("kh2", "khmer", "សំណួរពីរ", "ចម្លើយពីរ", True),
        instruction("en1", "english", "Question one", "Answer one", True),
        instruction("en2", "english", "Question two", "Answer two", True),
    ]
    benchmark_rows = [
        benchmark("b1", "khmer", "សំណួរ ១", "ចម្លើយ ១", "math", True),
        benchmark("b2", "english", "Question 2", "Answer 2", "math", True),
        benchmark("b3", "khmer", "សំណួរ ៣", "ចម្លើយ ៣", "translation", True),
        benchmark("b4", "english", "Question 4", "Answer 4", "translation", True),
    ]
    instruction_rows[0]["reviewer"] = ""
    benchmark_rows[0]["reviewed_at"] = "not-a-date"
    write_jsonl(instructions, instruction_rows)
    write_jsonl(benchmark_file, benchmark_rows)

    report = audit_dataset(instructions, benchmark_file, 2, 2, 2)

    assert report["training_ready"] is False
    assert report["benchmark_ready"] is False
    assert report["instruction_approved_missing_review_evidence"] == 1
    assert report["benchmark_approved_missing_review_evidence"] == 1


def test_approved_rows_reject_date_only_and_timezone_naive_review_times(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    instruction_rows = [
        instruction("kh1", "khmer", "សំណួរមួយ", "ចម្លើយមួយ", True),
        instruction("kh2", "khmer", "សំណួរពីរ", "ចម្លើយពីរ", True),
        instruction("en1", "english", "Question one", "Answer one", True),
        instruction("en2", "english", "Question two", "Answer two", True),
    ]
    benchmark_rows = [
        benchmark("b1", "khmer", "សំណួរ ១", "ចម្លើយ ១", "math", True),
        benchmark("b2", "english", "Question 2", "Answer 2", "math", True),
        benchmark("b3", "khmer", "សំណួរ ៣", "ចម្លើយ ៣", "translation", True),
        benchmark("b4", "english", "Question 4", "Answer 4", "translation", True),
    ]
    instruction_rows[0]["reviewed_at"] = "2026-01-01"
    benchmark_rows[0]["reviewed_at"] = "2026-01-01T00:00:00"
    write_jsonl(instructions, instruction_rows)
    write_jsonl(benchmark_file, benchmark_rows)

    report = audit_dataset(instructions, benchmark_file, 2, 2, 2)

    assert report["training_ready"] is False
    assert report["benchmark_ready"] is False
    assert report["instruction_approved_missing_review_evidence"] == 1
    assert report["benchmark_approved_missing_review_evidence"] == 1


def test_category_report_keeps_language_distributions_separate(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        instruction("kh2", "khmer", "២+២", "៤"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "2+2", "4"),
    ])
    rows = [
        benchmark("b1", "khmer", "សំណួរ ១", "ចម្លើយ ១", "math"),
        benchmark("b2", "english", "Question 2", "Answer 2", "math"),
    ]
    write_jsonl(benchmark_file, rows)
    data = [
        instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        instruction("kh2", "khmer", "២+២", "៤"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "2+2", "4"),
    ]
    for row in data:
        row["category"] = "conversation" if row["language"] == "khmer" and row["id"] == "kh1" or row["language"] == "english" and row["id"] == "en1" else "math_reasoning"
    write_jsonl(instructions, data)
    report = audit_dataset(instructions, benchmark_file, 2, 1, 1)
    assert report["instruction_by_language_and_category"] == {
        "english": {"conversation": 1, "math_reasoning": 1},
        "khmer": {"conversation": 1, "math_reasoning": 1},
    }
    assert report["instruction_category_coverage_by_language"] == {
        "english": 2, "khmer": 2
    }


@pytest.mark.parametrize("status", [None, 7, [], {}, True, "unknown"])
def test_audit_rejects_malformed_benchmark_review_status(tmp_path, status):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        instruction("kh2", "khmer", "អរគុណ", "មិនអីទេ"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "Thanks", "Welcome"),
    ])
    row = benchmark("b1", "khmer", "សំណួរ", "ចម្លើយ", "translation")
    row["review_status"] = status
    write_jsonl(benchmark_file, [row])

    with pytest.raises(ValueError, match=r"Benchmark line 1: review_status must be a string"):
        audit_dataset(instructions, benchmark_file, 2, 1, 1)


@pytest.mark.parametrize("status", ["approved", "pending", "rejected", "unspecified"])
def test_audit_accepts_documented_benchmark_review_statuses(tmp_path, status):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        instruction("kh2", "khmer", "អរគុណ", "មិនអីទេ"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "Thanks", "Welcome"),
    ])
    row = benchmark("b1", "khmer", "សំណួរ", "ចម្លើយ", "translation")
    row["review_status"] = status
    write_jsonl(benchmark_file, [row])

    report = audit_dataset(instructions, benchmark_file, 2, 1, 1)
    assert report["unverified_benchmark_cases"] == (0 if status == "approved" else 1)


@pytest.mark.parametrize("status", [None, 7, [], {}, True, "unknown", ""])
def test_audit_rejects_malformed_instruction_review_status(tmp_path, status):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    row = instruction("bad-review", "khmer", "សំណួរ", "ចម្លើយ")
    row["review_status"] = status
    write_jsonl(instructions, [
        row,
        instruction("kh2", "khmer", "អរគុណ", "មិនអីទេ"),
        instruction("en1", "english", "Hello", "Hi"),
        instruction("en2", "english", "Thanks", "Welcome"),
    ])
    write_jsonl(benchmark_file, [
        benchmark("b1", "khmer", "សំណួរ", "ចម្លើយ", "translation")
    ])

    with pytest.raises(ValueError, match=r"Instruction line 1: review_status must be a string"):
        audit_dataset(instructions, benchmark_file, 2, 1, 1)


@pytest.mark.parametrize("status", ["approved", "pending", "rejected", "unspecified"])
def test_audit_accepts_documented_instruction_review_statuses(tmp_path, status):
    instructions = tmp_path / "instructions.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    row = instruction("kh1", "khmer", "សួស្តី", "ជំរាបសួរ", approved=True)
    row["review_status"] = status
    write_jsonl(instructions, [
        row,
        instruction("kh2", "khmer", "អរគុណ", "មិនអីទេ", approved=True),
        instruction("en1", "english", "Hello", "Hi", approved=True),
        instruction("en2", "english", "Thanks", "Welcome", approved=True),
    ])
    write_jsonl(benchmark_file, [
        benchmark("b1", "khmer", "សំណួរ", "ចម្លើយ", "translation")
    ])

    report = audit_dataset(instructions, benchmark_file, 2, 1, 1)
    assert report["pending_instruction_reviews"] == (0 if status == "approved" else 1)
