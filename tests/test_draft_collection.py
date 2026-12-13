import json

import pytest

from yukk_ai.draft_collection import collect_pending_drafts


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def draft(identifier, instruction=None):
    return {
        "id": identifier,
        "language": "english",
        "instruction": instruction or f"Explain concept {identifier}",
        "response": f"A concise explanation for {identifier}.",
        "source": f"project-authored batch {identifier}",
        "license": "original project content",
        "permission_confirmed": True,
        "category": "general_knowledge",
        "review_status": "pending",
    }


def fixtures(tmp_path):
    incoming = tmp_path / "incoming.jsonl"
    approved = tmp_path / "approved.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    write_jsonl(approved, [{
        "id": "approved-1", "language": "english", "instruction": "Existing training prompt",
        "response": "Existing response", "source": "source-a", "license": "test",
        "permission_confirmed": True, "category": "writing", "review_status": "approved",
    }])
    write_jsonl(benchmark, [{
        "id": "benchmark-1", "language": "english", "prompt": "Benchmark-only prompt",
        "expected": "Benchmark answer", "category": "writing",
    }])
    return incoming, approved, benchmark


def test_collection_appends_only_valid_pending_rows_atomically(tmp_path):
    incoming, approved, benchmark = fixtures(tmp_path)
    output = tmp_path / "data" / "instructions_drafts.jsonl"
    write_jsonl(incoming, [draft("new-1"), draft("new-2")])
    report = collect_pending_drafts(incoming, output, approved, benchmark)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert report["added_count"] == 2
    assert report["draft_count"] == 2
    assert report["training_eligible"] is False
    assert all(row["review_status"] == "pending" for row in rows)
    assert json.loads(approved.read_text(encoding="utf-8").splitlines()[0])["id"] == "approved-1"


def test_collection_appends_to_existing_pending_file(tmp_path):
    incoming, approved, benchmark = fixtures(tmp_path)
    output = tmp_path / "drafts.jsonl"
    write_jsonl(output, [draft("old-1")])
    write_jsonl(incoming, [draft("new-1")])
    report = collect_pending_drafts(incoming, output, approved, benchmark)
    assert report["existing_count"] == 1
    assert report["draft_count"] == 2


def test_collection_rejects_bad_batch_without_changing_output(tmp_path):
    incoming, approved, benchmark = fixtures(tmp_path)
    output = tmp_path / "drafts.jsonl"
    original = [draft("old-1")]
    write_jsonl(output, original)
    write_jsonl(incoming, [{**draft("new-1"), "review_status": "approved"}])
    with pytest.raises(ValueError, match="pending"):
        collect_pending_drafts(incoming, output, approved, benchmark)
    assert [json.loads(x) for x in output.read_text(encoding="utf-8").splitlines()] == original


def test_collection_refuses_training_or_benchmark_output(tmp_path):
    incoming, approved, benchmark = fixtures(tmp_path)
    write_jsonl(incoming, [draft("new-1")])
    with pytest.raises(ValueError, match="approved training or benchmark"):
        collect_pending_drafts(incoming, approved, approved, benchmark)
    with pytest.raises(ValueError, match="approved training or benchmark"):
        collect_pending_drafts(incoming, benchmark, approved, benchmark)


def test_collection_rejects_same_input_and_output(tmp_path):
    incoming, approved, benchmark = fixtures(tmp_path)
    write_jsonl(incoming, [draft("new-1")])
    with pytest.raises(ValueError, match="must be different"):
        collect_pending_drafts(incoming, incoming, approved, benchmark)


def test_collection_rejects_duplicate_ids_and_benchmark_prompt(tmp_path):
    incoming, approved, benchmark = fixtures(tmp_path)
    output = tmp_path / "drafts.jsonl"
    write_jsonl(incoming, [draft("benchmark-1")])
    with pytest.raises(ValueError, match="duplicate ID"):
        collect_pending_drafts(incoming, output, approved, benchmark)
    write_jsonl(incoming, [draft("new-1", "Benchmark-only prompt")])
    with pytest.raises(ValueError, match="frozen benchmark prompt"):
        collect_pending_drafts(incoming, output, approved, benchmark)
    assert not output.exists()
