import json

from scripts.verify_training_gate import verify_training_readiness


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def make_instruction(identifier, prompt, response, language):
    return {
        "id": identifier, "language": language, "instruction": prompt, "response": response,
        "source": "test source", "license": "test license", "permission_confirmed": True, "category": "general_knowledge",
        "review_status": "approved", "reviewer": "Test Reviewer",
        "reviewed_at": "2026-01-01T00:00:00Z",
    }


def make_benchmark(identifier, prompt, expected, language, category):
    return {
        "id": identifier, "language": language, "prompt": prompt, "expected": expected,
        "category": category, "review_status": "approved",
        "reviewer": "Test Reviewer", "reviewed_at": "2026-01-01T00:00:00Z",
    }


def reviewed_fixture():
    instructions = [
        make_instruction(f"{lang}{i}", f"{lang} instruction about topic {i}", f"{lang} response number {i}", lang)
        for lang in ("english", "khmer") for i in range(20)
    ]
    benchmark = [
        make_benchmark(
            f"{lang}{i}", f"{lang} question on unrelated subject {i}", f"{lang} answer on separate matter {i}",
            lang, ("math", "translation", "logic", "science")[i % 4],
        )
        for lang in ("english", "khmer") for i in range(10)
    ]
    return instructions, benchmark


def test_training_gate_blocks_possible_benchmark_overlap(tmp_path):
    instructions_path = tmp_path / "instructions.jsonl"
    benchmark_path = tmp_path / "benchmark.jsonl"
    instructions, benchmark = reviewed_fixture()
    benchmark[0] = make_benchmark(
        "english0", instructions[0]["instruction"], instructions[0]["response"], "english", "math"
    )
    write_jsonl(instructions_path, instructions)
    write_jsonl(benchmark_path, benchmark)
    data_report, overlap_report, blockers = verify_training_readiness(instructions_path, benchmark_path)
    assert data_report["training_ready"] is True
    assert data_report["benchmark_ready"] is True
    assert overlap_report["candidate_pair_count"] >= 1
    assert any("overlap" in item for item in blockers)


def test_training_gate_passes_when_reviewed_data_is_independent(tmp_path):
    instructions_path = tmp_path / "instructions.jsonl"
    benchmark_path = tmp_path / "benchmark.jsonl"
    instructions, benchmark = reviewed_fixture()
    write_jsonl(instructions_path, instructions)
    write_jsonl(benchmark_path, benchmark)
    _, overlap_report, blockers = verify_training_readiness(instructions_path, benchmark_path)
    assert overlap_report["candidate_pair_count"] == 0
    assert blockers == []


def test_training_gate_blocks_pending_benchmark_review(tmp_path):
    instructions_path = tmp_path / "instructions.jsonl"
    benchmark_path = tmp_path / "benchmark.jsonl"
    instructions, benchmark = reviewed_fixture()
    benchmark[0]["review_status"] = "pending"
    write_jsonl(instructions_path, instructions)
    write_jsonl(benchmark_path, benchmark)

    data_report, overlap_report, blockers = verify_training_readiness(
        instructions_path, benchmark_path
    )

    assert data_report["training_ready"] is True
    assert data_report["benchmark_ready"] is False
    assert overlap_report["candidate_pair_count"] == 0
    assert any("Benchmark examples" in item for item in blockers)
