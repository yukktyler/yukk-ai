import json

from yukk_ai.benchmark_leakage import audit_benchmark_leakage, character_ngram_jaccard, jaccard, normalize


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_normalize_and_jaccard_support_unicode():
    assert normalize("  HELLO\nWorld  ") == "hello world"
    assert jaccard("សួស្តី ពិភពលោក", "សួស្តី មិត្ត") > 0


def test_flags_prompt_and_answer_overlap_without_mutating_files(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        {"id": "en1", "language": "english", "instruction": "What should an assistant do when uncertain?", "response": "I am not sure."},
        {"id": "kh1", "language": "khmer", "instruction": "បកប្រែទៅអង់គ្លេស៖ សូមអរគុណ។", "response": "Thank you."},
    ])
    write_jsonl(benchmark, [
        {"id": "b1", "language": "english", "prompt": "What should an assistant do when uncertain?", "expected": "I am not sure.", "category": "reasoning"},
        {"id": "b2", "language": "khmer", "prompt": "បកប្រែទៅអង់គ្លេស៖ សូមអរគុណ។", "expected": "Thank you.", "category": "translation"},
    ])
    before_i, before_b = instructions.read_bytes(), benchmark.read_bytes()
    report = audit_benchmark_leakage(instructions, benchmark)
    assert report["candidate_pair_count"] == 2
    assert report["status"] == "review_recommended"
    reasons = {reason for item in report["candidates"] for reason in item["reasons"]}
    assert "exact_prompt" in reasons
    assert "exact_expected_response_in_training" in reasons
    assert instructions.read_bytes() == before_i
    assert benchmark.read_bytes() == before_b


def test_no_overlap_report_is_not_a_claim_of_independence(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        {"id": "en1", "language": "english", "instruction": "Explain a bicycle", "response": "A bicycle has two wheels."},
    ])
    write_jsonl(benchmark, [
        {"id": "b1", "language": "english", "prompt": "Describe photosynthesis", "expected": "Plants use light.", "category": "science"},
    ])
    report = audit_benchmark_leakage(instructions, benchmark)
    assert report["status"] == "no_overlap_flags"
    assert any("not proof" in item for item in report["limitations"])



def test_character_ngrams_detect_partial_khmer_overlap():
    left = "សូមជួយបកប្រែប្រយោគនេះទៅជាភាសាអង់គ្លេស"
    right = "ជួយបកប្រែប្រយោគនេះទៅជាភាសាអង់គ្លេសផង"
    assert character_ngram_jaccard(left, right) > 0.35


def test_character_ngram_overlap_is_reported_for_khmer_prompt(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        {"id": "kh1", "language": "khmer",
         "instruction": "សូមជួយបកប្រែប្រយោគនេះទៅជាភាសាអង់គ្លេស",
         "response": "This is a sample translation."},
    ])
    write_jsonl(benchmark, [
        {"id": "b1", "language": "khmer",
         "prompt": "ជួយបកប្រែប្រយោគនេះទៅជាភាសាអង់គ្លេសផង",
         "expected": "A different answer.", "category": "translation"},
    ])
    report = audit_benchmark_leakage(
        instructions, benchmark, prompt_char_similarity_threshold=0.30
    )
    assert report["candidate_pair_count"] == 1
    assert "similar_prompt_character_ngrams" in report["candidates"][0]["reasons"]
