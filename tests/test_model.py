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
