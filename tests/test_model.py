import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import ByteTokenizer, UnicodeTokenizer


def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    text = "YUKK AI សួស្តី"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_unicode_tokenizer_round_trip_and_compression():
    text = "YUKK AI សួស្តី និងភាសាខ្មែរ"
    tokenizer = UnicodeTokenizer.fit(text)
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert len(ids) == len(text)
    assert len(ids) < len(text.encode("utf-8"))


def test_unicode_tokenizer_serialization_and_unknown_character():
    tokenizer = UnicodeTokenizer.fit("hello សួស្តី")
    restored = UnicodeTokenizer.from_dict(tokenizer.to_dict())
    assert restored.decode(restored.encode("hello")) == "hello"
    assert restored.encode("🙂") == [UnicodeTokenizer.UNK_ID]



def test_unicode_tokenizer_v3_normalizes_canonical_unicode_equivalents():
    import unicodedata
    composed = "café សួស្តី"
    decomposed = unicodedata.normalize("NFD", composed)
    tokenizer = UnicodeTokenizer.fit(composed)
    assert tokenizer.to_dict()["type"] == "unicode_codepoint_v3"
    assert tokenizer.encode(composed) == tokenizer.encode(decomposed)
    assert tokenizer.decode(tokenizer.encode(decomposed)) == composed


def test_legacy_unicode_tokenizer_versions_keep_legacy_encoding():
    legacy = {"type": "unicode_codepoint_v2", "vocab_size": 6, "characters": ["e", "́", "x"]}
    tokenizer = UnicodeTokenizer.from_dict(legacy)
    assert tokenizer.to_dict()["type"] == "unicode_codepoint_v2"
    assert tokenizer.encode("é") == [tokenizer.char_to_id["e"], tokenizer.char_to_id["́"]]

def test_model_forward_and_loss():
    config = ModelConfig(vocab_size=300, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = YukkLanguageModel(config)
    x = torch.randint(0, 300, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 300)
    assert loss is not None and torch.isfinite(loss)


def test_benchmark_loader_validates_bilingual_cases(tmp_path):
    from evaluate_benchmark import load_cases
    path = tmp_path / "benchmark.jsonl"
    path.write_text(
        '{"id":"en-1","language":"english","prompt":"Q","expected":"A","category":"basic"}\n'
        '{"id":"km-1","language":"khmer","prompt":"សំណួរ","expected":"ចម្លើយ","category":"basic"}\n',
        encoding="utf-8",
    )
    assert [row["language"] for row in load_cases(path)] == ["english", "khmer"]


def test_benchmark_loader_rejects_duplicate_ids(tmp_path):
    import pytest
    from evaluate_benchmark import load_cases
    path = tmp_path / "benchmark.jsonl"
    row = '{"id":"dup","language":"english","prompt":"Q","expected":"A","category":"basic"}'
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate benchmark id"):
        load_cases(path)


def test_greedy_generation_is_deterministic():
    config = ModelConfig(block_size=8, n_embd=16, n_head=4, n_layer=1, dropout=0.0)
    model = YukkLanguageModel(config).eval()
    prompt = torch.tensor([[65, 66]], dtype=torch.long)
    first = model.generate(prompt.clone(), max_new_tokens=4, temperature=0.0)
    second = model.generate(prompt.clone(), max_new_tokens=4, temperature=0.0)
    assert torch.equal(first, second)


def test_generation_rejects_negative_temperature():
    import pytest
    config = ModelConfig(block_size=8, n_embd=16, n_head=4, n_layer=1, dropout=0.0)
    model = YukkLanguageModel(config)
    with pytest.raises(ValueError, match="non-negative"):
        model.generate(torch.tensor([[1, 2]]), max_new_tokens=1, temperature=-0.1)


def test_generation_stops_at_eos_token():
    config = ModelConfig(vocab_size=4, block_size=8, n_embd=16, n_head=4, n_layer=1, dropout=0.0)
    model = YukkLanguageModel(config).eval()

    def always_eos(input_ids, targets=None):
        logits = torch.zeros(input_ids.size(0), input_ids.size(1), 4)
        logits[:, :, 3] = 10.0
        return logits, None

    model.forward = always_eos
    prompt = torch.tensor([[1, 2]], dtype=torch.long)
    output = model.generate(prompt, max_new_tokens=8, temperature=0.0, eos_id=3)
    assert output.tolist() == [[1, 2, 3]]


def test_benchmark_normalization_handles_unicode_and_whitespace():
    from evaluate_benchmark import normalize_answer
    assert normalize_answer("  HELLO\nworld  ") == "hello world"
    assert normalize_answer("សួស្តី") == normalize_answer("សួស្តី")


def test_character_f1_is_diagnostic_and_handles_empty_output():
    from evaluate_benchmark import character_f1
    assert character_f1("hello", "hello") == 1.0
    assert character_f1("", "answer") == 0.0
    assert 0.0 < character_f1("cat", "car") < 1.0


def test_benchmark_summary_reports_empty_outputs_and_both_languages():
    from evaluate_benchmark import summarize
    rows = [
        {"id":"en1","language":"english","category":"basic","passed":False,
         "normalized_exact_match":False,"character_f1":0.0,"empty_output":True},
        {"id":"km1","language":"khmer","category":"basic","passed":True,
         "normalized_exact_match":True,"character_f1":1.0,"empty_output":False},
    ]
    summary = summarize(rows)
    assert summary["overall"]["total"] == 2
    assert summary["overall"]["empty_outputs"] == 1
    assert summary["english"]["exact_accuracy"] == 0.0
    assert summary["khmer"]["normalized_exact_accuracy"] == 1.0



def test_pretraining_evaluation_is_deterministic_and_restores_mode():
    from train import estimate_loss
    config = ModelConfig(vocab_size=20, block_size=8, n_embd=16, n_head=4, n_layer=1, dropout=0.2)
    model = YukkLanguageModel(config)
    train_ids = torch.arange(40) % config.vocab_size
    val_ids = (torch.arange(37) + 3) % config.vocab_size
    first = estimate_loss(model, train_ids, val_ids, config, batch_size=2, device="cpu", batches=3)
    second = estimate_loss(model, train_ids, val_ids, config, batch_size=2, device="cpu", batches=3)
    assert first == second
    assert model.training


def test_pretraining_evaluation_rejects_short_data():
    import pytest
    from train import estimate_loss
    config = ModelConfig(vocab_size=20, block_size=8, n_embd=16, n_head=4, n_layer=1)
    model = YukkLanguageModel(config)
    with pytest.raises(ValueError, match="at least 9 tokens"):
        estimate_loss(model, torch.arange(8), torch.arange(20), config, 2, "cpu", 2)


def test_pretraining_tokenizer_fits_training_text_only():
    from train import fit_training_tokenizer
    tokenizer = fit_training_tokenizer("hello សួស្តី")
    assert tokenizer.encode("hello")
    assert tokenizer.encode("🙂") == [UnicodeTokenizer.UNK_ID]


def test_benchmark_summary_separates_review_status_from_language_and_category():
    from evaluate_benchmark import summarize
    rows = [
        {"id": "approved-en", "language": "english", "category": "basic", "review_status": "approved",
         "passed": True, "normalized_exact_match": True, "character_f1": 1.0, "empty_output": False},
        {"id": "pending-km", "language": "khmer", "category": "translation", "review_status": "pending",
         "passed": False, "normalized_exact_match": False, "character_f1": 0.2, "empty_output": False},
    ]
    summary = summarize(rows)
    assert summary["overall"]["total"] == 2
    assert summary["review:approved"]["total"] == 1
    assert summary["review:pending"]["total"] == 1
    assert summary["review:pending"]["exact_accuracy"] == 0.0

def test_benchmark_summary_keeps_pending_cases_out_of_approved_metrics():
    from evaluate_benchmark import summarize
    rows = [
        {"id": "a1", "language": "english", "category": "basic", "review_status": "approved",
         "passed": True, "normalized_exact_match": True, "character_f1": 1.0, "empty_output": False},
        {"id": "p1", "language": "english", "category": "basic", "review_status": "pending",
         "passed": False, "normalized_exact_match": False, "character_f1": 0.0, "empty_output": False},
        {"id": "u1", "language": "khmer", "category": "basic",
         "passed": False, "normalized_exact_match": False, "character_f1": 0.1, "empty_output": False},
    ]
    summary = summarize(rows)
    assert summary["overall"]["total"] == 3
    assert summary["review:approved"]["total"] == 1
    assert summary["review:approved"]["exact_accuracy"] == 1.0
    assert summary["review:pending"]["total"] == 1
    assert summary["review:unspecified"]["total"] == 1


import unicodedata

from yukk_ai.tokenizer import BPETokenizer, UnicodeTokenizer


def test_bpe_round_trip_and_serialization_for_khmer_and_english():
    text = "YUKK AI សួស្តី សួស្តី world world"
    tokenizer = BPETokenizer.fit(text, vocab_size=80)
    restored = BPETokenizer.from_dict(tokenizer.to_dict())
    assert tokenizer.to_dict()["type"] == "unicode_bpe_v1"
    assert restored.decode(restored.encode(text)) == text
    assert restored.vocab_size == tokenizer.vocab_size


def test_bpe_normalizes_nfc_and_handles_unknown_characters():
    text = "café សួស្តី"
    decomposed = unicodedata.normalize("NFD", text)
    tokenizer = BPETokenizer.fit(text, vocab_size=40)
    assert tokenizer.encode(text) == tokenizer.encode(decomposed)
    assert tokenizer.decode(tokenizer.encode(decomposed)) == text
    assert BPETokenizer.UNK_ID in tokenizer.encode("🙂")


def test_bpe_merges_repeated_pairs_and_reduces_token_count():
    text = "abababab សួស្តីសួស្តី"
    tokenizer = BPETokenizer.fit(text, vocab_size=40)
    encoded = tokenizer.encode(text)
    assert tokenizer.merges
    assert len(encoded) < len(text)
    assert tokenizer.decode(encoded) == text


def test_bpe_rejects_invalid_serialized_vocab_and_empty_training_text():
    import pytest
    with pytest.raises(ValueError, match="empty"):
        BPETokenizer.fit("")
    with pytest.raises(ValueError, match="vocabulary size"):
        BPETokenizer.from_dict({
            "type": "unicode_bpe_v1", "vocab_size": 999,
            "characters": ["a"], "merges": []
        })


def test_bpe_does_not_merge_across_unknown_codepoints():
    tokenizer = BPETokenizer.fit("abababab", vocab_size=10)
    encoded = tokenizer.encode("ab🙂ab")
    assert encoded.count(BPETokenizer.UNK_ID) == 1
    assert tokenizer.decode(encoded) == "ab�ab"


def test_legacy_unicode_tokenizer_remains_independent_of_bpe():
    tokenizer = UnicodeTokenizer.fit("hello សួស្តី")
    assert tokenizer.to_dict()["type"] == "unicode_codepoint_v3"
    assert UnicodeTokenizer.from_dict(tokenizer.to_dict()).decode(tokenizer.encode("hello")) == "hello"


def test_tokenizer_comparison_fits_training_only_and_reports_held_out_metrics():
    from yukk_ai.tokenizer_comparison import compare_tokenizers

    report = compare_tokenizers(
        "hello hello សួស្តី សួស្តី",
        "hello 🙂 សួស្តី",
        bpe_vocab_size=32,
    )
    assert report["training"]["bpe_merge_count"] > 0
    assert report["evaluation"]["overall"]["unicode_codepoint_v3"]["unknown_tokens"] == 1
    assert report["evaluation"]["overall"]["unicode_bpe_v1"]["unknown_tokens"] == 1
    assert 0.0 <= report["evaluation"]["overall"]["bpe_token_count_reduction_vs_codepoint"] <= 1.0
    assert any("not evidence of better language quality" in note for note in report["limitations"])


def test_tokenizer_comparison_rejects_empty_splits():
    import pytest
    from yukk_ai.tokenizer_comparison import compare_tokenizers

    with pytest.raises(ValueError, match="Training text"):
        compare_tokenizers("", "evaluation")
    with pytest.raises(ValueError, match="Evaluation text"):
        compare_tokenizers("training", "")


def test_bpe_rejects_malformed_merge_pairs():
    import pytest

    with pytest.raises(ValueError, match="exactly two string tokens"):
        BPETokenizer.from_dict({
            "type": "unicode_bpe_v1", "vocab_size": 5,
            "characters": ["a", "b"], "merges": ["ab"]
        })


def test_tokenizer_comparison_reports_khmer_and_english_separately():
    from yukk_ai.tokenizer_comparison import compare_tokenizers

    report = compare_tokenizers(
        "English hello world. Khmer សួស្តី ពិភពលោក។",
        "English held out. Khmer សួស្តី។",
        bpe_vocab_size=40,
        language_evaluations={
            "english": "hello hello world",
            "khmer": "សួស្តី ពិភពលោក។",
        },
    )
    by_language = report["evaluation"]["by_language"]
    assert set(by_language) == {"english", "khmer"}
    for language in ("english", "khmer"):
        assert "unknown_character_rate" in by_language[language]["unicode_bpe_v1"]
        assert "bpe_token_count_reduction_vs_codepoint" in by_language[language]
    assert "evaluation" in report["limitations"][3]


def test_tokenizer_comparison_rejects_unknown_language_keys():
    import pytest
    from yukk_ai.tokenizer_comparison import compare_tokenizers

    with pytest.raises(ValueError, match="Unsupported language"):
        compare_tokenizers("training text", "evaluation text", language_evaluations={"french": "bonjour"})
