import json

import pytest
import torch

from yukk_ai.config import ModelConfig
from yukk_ai.instructions import load_instruction_examples, prepare_instructions, split_instruction_examples
from yukk_ai.model import YukkLanguageModel


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def example(identifier, language, instruction, response):
    return {"id": identifier, "language": language, "instruction": instruction, "response": response,
            "source": "synthetic test fixture", "license": "test-only", "category": "conversation",
            "permission_confirmed": True, "review_status": "approved", "reviewer": "test-reviewer",
            "reviewed_at": "2026-01-01T00:00:00Z"}


def test_bilingual_split_and_report(tmp_path):
    manifest = tmp_path / "data" / "instructions.jsonl"
    rows = [
        {**example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"), "source": "source-a"},
        {**example("en1", "english", "Hello", "Hi there"), "source": "source-a"},
        {**example("kh2", "khmer", "អរគុណ", "មិនអីទេ"), "source": "source-b"},
        {**example("en2", "english", "Thanks", "You're welcome"), "source": "source-b"},
    ]
    write_jsonl(manifest, rows)
    report = prepare_instructions(manifest, tmp_path / "out", seed=3)
    assert report["train_by_language"] == {"english": 1, "khmer": 1}
    assert report["validation_by_language"] == {"english": 1, "khmer": 1}
    assert report["split_method"] == "source_group"
    assert set(report["train_sources"]).isdisjoint(report["validation_sources"])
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
    first_response_target = next(i for i, value in enumerate(labels) if value != -100)
    assert ids[first_response_target] == ByteTokenizer().encode("\n")[0]
    assert labels[first_response_target] == ByteTokenizer().encode("ចម្លើយ")[0]


def test_long_prompt_keeps_response_inside_context():
    from train_sft import encode_example
    from yukk_ai.tokenizer import ByteTokenizer
    row = example("long", "english", "question " * 100, "answer")
    ids, labels = encode_example(row, ByteTokenizer(), 128)
    assert len(ids) <= 128
    assert any(value != -100 for value in labels)


def test_pretrained_checkpoint_initialization(tmp_path):
    from train_sft import load_initial_model
    from yukk_ai.tokenizer import UnicodeTokenizer
    tokenizer = UnicodeTokenizer.fit("abc")
    config = ModelConfig(vocab_size=tokenizer.vocab_size)
    source = YukkLanguageModel(config)
    checkpoint = tmp_path / "base.pt"
    torch.save({"model": source.state_dict(), "config": config.to_dict(),
                "tokenizer": tokenizer.to_dict()}, checkpoint)
    loaded, restored_tokenizer = load_initial_model(config, "cpu", checkpoint)
    for key, value in source.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])
    assert restored_tokenizer.decode(restored_tokenizer.encode("abc")) == "abc"
    assert restored_tokenizer.eos_id is not None


def test_pretrained_checkpoint_config_mismatch(tmp_path):
    from train_sft import load_initial_model
    config = ModelConfig()
    different = ModelConfig(n_embd=64, n_head=4)
    checkpoint = tmp_path / "base.pt"
    from yukk_ai.tokenizer import UnicodeTokenizer
    torch.save({"model": YukkLanguageModel(different).state_dict(), "config": different.to_dict(),
                "tokenizer": UnicodeTokenizer.fit("abc").to_dict()}, checkpoint)
    with pytest.raises(SystemExit, match="config does not match"):
        load_initial_model(config, "cpu", checkpoint)

def test_collate_preserves_exact_examples_without_resampling():
    from train_sft import collate_examples
    rows = [([11, 12], [-100, 12]), ([21], [21]), ([31, 32, 33], [-100, 32, 33])]
    x, y = collate_examples(rows, 4, "cpu")
    assert x.tolist() == [[11, 12, 0, 0], [21, 0, 0, 0], [31, 32, 33, 0]]
    assert y.tolist() == [[-100, 12, -100, -100], [21, -100, -100, -100],
                          [-100, 32, 33, -100]]


def test_sft_validation_is_deterministic_and_includes_partial_batch():
    from types import SimpleNamespace
    from train_sft import evaluate
    config = ModelConfig(block_size=8, n_embd=16, n_head=4, n_layer=1, dropout=0.0)
    model = YukkLanguageModel(config)
    examples = [
        ([1, 2, 3], [-100, 2, 3]),
        ([4, 5], [-100, 5]),
        ([6, 7, 8, 9], [-100, 7, 8, 9]),
    ]
    args = SimpleNamespace(batch_size=2)
    first = evaluate(model, examples, args, "cpu")
    second = evaluate(model, examples, args, "cpu")
    assert first == pytest.approx(second, rel=0, abs=1e-7)
    assert model.training

def test_duplicate_instruction_ids_are_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [
        example("same-id", "english", "Question one", "Answer one"),
        example("same-id", "khmer", "សំណួរពីរ", "ចម្លើយពីរ"),
    ])
    with pytest.raises(ValueError, match="duplicate example id"):
        load_instruction_examples(path)


def test_non_string_language_is_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    row = example("bad-language", "english", "Question", "Answer")
    row["language"] = ["english"]
    write_jsonl(path, [row])
    with pytest.raises(ValueError, match="language must be"):
        load_instruction_examples(path)



def test_sft_batch_uses_unique_examples_when_dataset_is_large_enough():
    from train_sft import make_batch
    examples = [([token], [token]) for token in range(10, 18)]
    x, y = make_batch(examples, batch_size=8, block_size=2, device="cpu")
    assert x.shape == (8, 2)
    assert len(set(x[:, 0].tolist())) == 8
    assert y.shape == x.shape



def test_source_level_split_rejects_single_source_per_language():
    rows = [
        {**example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"), "source": "shared"},
        {**example("kh2", "khmer", "អរគុណ", "មិនអីទេ"), "source": "shared"},
        {**example("en1", "english", "Hello", "Hi there"), "source": "shared"},
        {**example("en2", "english", "Thanks", "You're welcome"), "source": "shared"},
    ]
    with pytest.raises(ValueError, match="distinct sources"):
        split_instruction_examples(rows)


def test_source_level_split_keeps_shared_source_together():
    rows = []
    for source in ("source-a", "source-b", "source-c", "source-d"):
        rows.append({**example(f"{source}-kh", "khmer", f"សំណួរ {source}", f"ចម្លើយ {source}"), "source": source})
        rows.append({**example(f"{source}-en", "english", f"Question {source}", f"Answer {source}"), "source": source})
    train, validation = split_instruction_examples(rows, validation_ratio=0.25, seed=11)
    train_sources = {row["source"] for row in train}
    validation_sources = {row["source"] for row in validation}
    assert train_sources.isdisjoint(validation_sources)
    assert {row["language"] for row in train} == {"khmer", "english"}
    assert {row["language"] for row in validation} == {"khmer", "english"}


def test_unknown_instruction_category_is_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    row = example("bad-category", "english", "Question", "Answer")
    row["category"] = "miscellaneous"
    write_jsonl(path, [row])
    with pytest.raises(ValueError, match="unsupported category"):
        load_instruction_examples(path)



def test_training_preparation_rejects_pending_examples(tmp_path):
    manifest = tmp_path / "data" / "instructions.jsonl"
    rows = [
        {**example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"), "source": "source-a"},
        {**example("en1", "english", "Hello", "Hi"), "source": "source-a"},
        {**example("kh2", "khmer", "អរគុណ", "មិនអីទេ"), "source": "source-b"},
        {**example("en2", "english", "Thanks", "Welcome"), "source": "source-b"},
    ]
    rows[0]["review_status"] = "pending"
    write_jsonl(manifest, rows)
    output_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="review_status=approved"):
        prepare_instructions(manifest, output_dir)
    # A failed preflight must not create even an empty training output directory.
    assert not output_dir.exists()


def test_training_preparation_requires_reviewer_evidence(tmp_path):
    manifest = tmp_path / "data" / "instructions.jsonl"
    rows = [
        {**example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"), "source": "source-a"},
        {**example("en1", "english", "Hello", "Hi"), "source": "source-a"},
        {**example("kh2", "khmer", "អរគុណ", "មិនអីទេ"), "source": "source-b"},
        {**example("en2", "english", "Thanks", "Welcome"), "source": "source-b"},
    ]
    rows[0]["reviewer"] = ""
    write_jsonl(manifest, rows)
    with pytest.raises(ValueError, match="named reviewer"):
        prepare_instructions(manifest, tmp_path / "out")


def test_training_preparation_rejects_invalid_review_timestamp(tmp_path):
    manifest = tmp_path / "data" / "instructions.jsonl"
    rows = [
        {**example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"), "source": "source-a"},
        {**example("en1", "english", "Hello", "Hi"), "source": "source-a"},
        {**example("kh2", "khmer", "អរគុណ", "មិនអីទេ"), "source": "source-b"},
        {**example("en2", "english", "Thanks", "Welcome"), "source": "source-b"},
    ]
    rows[0]["reviewed_at"] = "not-a-date"
    write_jsonl(manifest, rows)
    with pytest.raises(ValueError, match="ISO-8601"):
        prepare_instructions(manifest, tmp_path / "out")


def test_training_preparation_rejects_timezone_naive_review_timestamp(tmp_path):
    manifest = tmp_path / "data" / "instructions.jsonl"
    rows = [
        {**example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"), "source": "source-a"},
        {**example("en1", "english", "Hello", "Hi"), "source": "source-a"},
        {**example("kh2", "khmer", "អរគុណ", "មិនអីទេ"), "source": "source-b"},
        {**example("en2", "english", "Thanks", "Welcome"), "source": "source-b"},
    ]
    rows[0]["reviewed_at"] = "2026-01-01T00:00:00"
    write_jsonl(manifest, rows)
    with pytest.raises(ValueError, match="must include a timezone"):
        prepare_instructions(manifest, tmp_path / "out")
    assert not (tmp_path / "out" / "train.jsonl").exists()


def test_training_preparation_accepts_explicit_utc_offset(tmp_path):
    manifest = tmp_path / "data" / "instructions.jsonl"
    rows = [
        {**example("kh1", "khmer", "សួស្តី", "ជំរាបសួរ"), "source": "source-a"},
        {**example("en1", "english", "Hello", "Hi"), "source": "source-a"},
        {**example("kh2", "khmer", "អរគុណ", "មិនអីទេ"), "source": "source-b"},
        {**example("en2", "english", "Thanks", "Welcome"), "source": "source-b"},
    ]
    rows[0]["reviewed_at"] = "2026-01-01T05:30:00+05:30"
    write_jsonl(manifest, rows)

    report = prepare_instructions(manifest, tmp_path / "out")

    assert report["train_examples"] + report["validation_examples"] == 4
    assert (tmp_path / "out" / "train.jsonl").exists()
    assert (tmp_path / "out" / "validation.jsonl").exists()
