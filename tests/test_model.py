import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import ByteTokenizer


def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    text = "YUKK AI សួស្តី"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_model_forward_and_loss():
    config = ModelConfig(block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = YukkLanguageModel(config)
    x = torch.randint(0, 256, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 256)
    assert loss is not None and torch.isfinite(loss)

def test_benchmark_loader_validates_bilingual_cases(tmp_path):
    from evaluate_benchmark import load_cases
    path = tmp_path / "benchmark.jsonl"
    path.write_text(
        '{"id":"en-1","language":"english","prompt":"Q","expected":"A","category":"basic"}\\n'
        '{"id":"km-1","language":"khmer","prompt":"សំណួរ","expected":"ចម្លើយ","category":"basic"}\\n',
        encoding="utf-8",
    )
    assert [row["language"] for row in load_cases(path)] == ["english", "khmer"]


def test_benchmark_loader_rejects_duplicate_ids(tmp_path):
    import pytest
    from evaluate_benchmark import load_cases
    path = tmp_path / "benchmark.jsonl"
    row = '{"id":"dup","language":"english","prompt":"Q","expected":"A","category":"basic"}'
    path.write_text(row + "\\n" + row + "\\n", encoding="utf-8")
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

