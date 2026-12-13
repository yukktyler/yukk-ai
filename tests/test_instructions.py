import json

import pytest

from yukk_ai.instructions import load_instruction_examples, prepare_instructions, split_instruction_examples


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def example(identifier, language, instruction, response):
    return {"id": identifier, "language": language, "instruction": instruction, "response": response,
            "source": "synthetic test fixture", "license": "test-only",
            "permission_confirmed": True}


def test_bilingual_split_and_report(tmp_path):
    manifest = tmp_path / "data" / "instructions.jsonl"
    rows = [
        example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"),
        example("kh2", "khmer", "អរគុណ", "មិនអីទេ"),
        example("en1", "english", "Hello", "Hi there"),
        example("en2", "english", "Thanks", "You're welcome"),
    ]
    write_jsonl(manifest, rows)
    report = prepare_instructions(manifest, tmp_path / "out", seed=3)
    assert report["train_by_language"] == {"english": 1, "khmer": 1}
    assert report["validation_by_language"] == {"english": 1, "khmer": 1}
    assert (tmp_path / "out" / "train.jsonl").exists()


def test_permission_required(tmp_path):
    row = example("x", "english", "Question", "Answer")
    row["permission_confirmed"] = False
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [row])
    with pytest.raises(ValueError, match="permission"):
        load_instruction_examples(path)


def test_duplicate_instruction_pairs_removed(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [
        example("one", "english", "Same question", "Same answer"),
        example("two", "english", "Same question", "Same answer"),
    ])
    assert len(load_instruction_examples(path)) == 1


def test_each_language_needs_two_examples():
    rows = [example("e1", "english", "Q1", "A1"), example("e2", "english", "Q2", "A2")]
    with pytest.raises(ValueError, match="khmer"):
        split_instruction_examples(rows)


def test_response_only_masking():
    from train_sft import encode_example
    from yukk_ai.tokenizer import ByteTokenizer
    ids, labels = encode_example(example("kh", "khmer", "សំណួរ", "ចម្លើយ"), ByteTokenizer(), 128)
    assert labels[0] == -100
    assert any(value != -100 for value in labels)
    assert len(ids) == len(labels)
