import json

from scripts.verify_training_gate import verify_training_readiness


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def make_instruction(identifier, prompt, response):
    return {
        "id": identifier, "language": "english", "instruction": prompt, "response": response,
        "source": "test source", "license": "test license", "permission_confirmed": True,
        "review_status": "approved",
    }


def make_benchmark(identifier, prompt, expected):
    return {
        "id": identifier, "language": "english", "prompt": prompt, "expected": expected,
        "category": "general", "review_status": "approved",
    }


def test_training_gate_blocks_possible_benchmark_overlap(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    instruction_rows = [
        make_instruction(f"i{i}", f"Instruction about topic {i}", f"Response number {i}")
        for i in range(20)
    ]
    benchmark_rows = [
        make_benchmark(f"b{i}", f"Question about topic {i}", f"Expected answer {i}")
        for i in range(10)
    ]
    benchmark_rows[0] = make_benchmark("b0", instruction_rows[0]["instruction"], instruction_rows[0]["response"])
    write_jsonl(instructions, instruction_rows)
    write_jsonl(benchmark, benchmark_rows)
    data_report, overlap_report, blockers = verify_training_readiness(instructions, benchmark)
    assert data_report["training_ready"] is True
    assert overlap_report["candidate_pair_count"] >= 1
    assert any("overlap" in item for item in blockers)


def test_training_gate_passes_when_reviewed_data_is_independent(tmp_path):
    instructions = tmp_path / "instructions.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    write_jsonl(instructions, [
        make_instruction(f"i{i}", f"Explain unique concept {i}", f"Response about unique concept {i}")
        for i in range(20)
    ])
    write_jsonl(benchmark, [
        make_benchmark(f"b{i}", f"Question on unrelated subject {i}", f"Answer on separate matter {i}")
        for i in range(10)
    ])
    _, overlap_report, blockers = verify_training_readiness(instructions, benchmark)
    assert overlap_report["candidate_pair_count"] == 0
    assert blockers == []
