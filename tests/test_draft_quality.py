import json

import pytest

from yukk_ai.draft_quality import audit_instruction_drafts


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows), encoding="utf-8")


def draft(identifier="draft-1", language="english", instruction="Explain a rainbow",
          response="A rainbow is caused by light interacting with water droplets."):
    return {
        "id": identifier, "language": language, "instruction": instruction, "response": response,
        "source": "original draft authored for YUKK AI", "license": "original project content",
        "permission_confirmed": True, "category": "general_knowledge", "review_status": "pending",
    }


def approved():
    return [{
        "id": "approved-1", "language": "english", "instruction": "What is 2+2?",
        "response": "4", "source": "fixture", "license": "test", "permission_confirmed": True,
        "category": "math_reasoning", "review_status": "approved",
    }]


def benchmark():
    return [{
        "id": "bench-1", "language": "english", "prompt": "Translate hello to Khmer",
        "expected": "សួស្តី", "category": "translation",
    }]


def setup_files(tmp_path, drafts):
    draft_file = tmp_path / "drafts.jsonl"
    approved_file = tmp_path / "approved.jsonl"
    benchmark_file = tmp_path / "benchmark.jsonl"
    write_jsonl(draft_file, drafts)
    write_jsonl(approved_file, approved())
    write_jsonl(benchmark_file, benchmark())
    return draft_file, approved_file, benchmark_file


def test_valid_drafts_are_pending_and_never_training_eligible(tmp_path):
    paths = setup_files(tmp_path, [draft(), draft("draft-2", "khmer", "តើមេឃពណ៌អ្វី?", "ពណ៌ខៀវ។")])
    report = audit_instruction_drafts(*paths)
    assert report["draft_count"] == 2
    assert report["by_language"] == {"english": 1, "khmer": 1}
    assert report["status"] == "pending_only"
    assert report["training_eligible"] is False


@pytest.mark.parametrize("changes, message", [
    ({"review_status": "approved"}, "pending"),
    ({"reviewer": "self"}, "approval evidence"),
    ({"permission_confirmed": False}, "permission"),
    ({"category": "made_up"}, "unsupported category"),
    ({"source": ""}, "non-empty"),
    ({"language": "fr"}, "language"),
])
def test_invalid_draft_metadata_fails_closed(tmp_path, changes, message):
    row = draft()
    row.update(changes)
    paths = setup_files(tmp_path, [row])
    with pytest.raises(ValueError, match=message):
        audit_instruction_drafts(*paths)


def test_draft_id_cannot_collide_with_training_or_benchmark(tmp_path):
    paths = setup_files(tmp_path, [draft("approved-1")])
    with pytest.raises(ValueError, match="duplicate ID"):
        audit_instruction_drafts(*paths)
    paths = setup_files(tmp_path, [draft("bench-1")])
    with pytest.raises(ValueError, match="duplicate ID"):
        audit_instruction_drafts(*paths)


def test_duplicate_draft_content_is_rejected(tmp_path):
    paths = setup_files(tmp_path, [draft(), draft("draft-2")])
    with pytest.raises(ValueError, match="duplicate instruction/response"):
        audit_instruction_drafts(*paths)


def test_benchmark_prompt_collision_is_rejected(tmp_path):
    paths = setup_files(tmp_path, [draft(instruction="  Translate   hello to Khmer ")])
    with pytest.raises(ValueError, match="frozen benchmark prompt"):
        audit_instruction_drafts(*paths)


def test_malformed_jsonl_is_rejected(tmp_path):
    draft_file, approved_file, benchmark_file = setup_files(tmp_path, [draft()])
    draft_file.write_text("{not-json}\\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        audit_instruction_drafts(draft_file, approved_file, benchmark_file)
