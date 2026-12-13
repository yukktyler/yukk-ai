"""Unicode code-point tokenizer for compact Khmer/English starter models.

Unlike UTF-8 byte tokenization, each Unicode code point maps to one token.
This is still not a learned subword tokenizer: combining marks remain separate
tokens and unseen characters map to UNK. The vocabulary is fitted only on the
training corpus and is serialized into each checkpoint.
"""
from __future__ import annotations

class UnicodeTokenizer:
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, characters: list[str]):
        unique = sorted({ch for ch in characters if ch})
        self.id_to_char = ["", "�"] + unique
        self.char_to_id = {ch: i + 2 for i, ch in enumerate(unique)}

    @classmethod
    def fit(cls, text: str) -> "UnicodeTokenizer":
        return cls(list(text))

    @classmethod
    def from_dict(cls, data: dict) -> "UnicodeTokenizer":
        chars = data.get("characters")
        if not isinstance(chars, list) or any(not isinstance(ch, str) or len(ch) != 1 for ch in chars):
            raise ValueError("Invalid serialized Unicode tokenizer vocabulary.")
        tokenizer = cls(chars)
        if data.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match its contents.")
        return tokenizer

    def to_dict(self) -> dict:
        return {"type": "unicode_codepoint_v1", "vocab_size": self.vocab_size,
                "characters": self.id_to_char[2:]}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_char)

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id.get(ch, self.UNK_ID) for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        chars = []
        for token_id in token_ids:
            idx = int(token_id)
            if idx <= self.PAD_ID:
                continue
            chars.append(self.id_to_char[idx] if idx < len(self.id_to_char) else "�")
        return "".join(chars)


class ByteTokenizer:
    """Legacy byte tokenizer retained only for loading old research checkpoints."""
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        raw = bytes(max(0, min(255, int(token_id))) for token_id in token_ids)
        return raw.decode("utf-8", errors="replace")
