"""Unicode code-point tokenizer with NFC normalization and explicit EOS support.

Version 3 normalizes text to Unicode NFC before fitting and encoding. Legacy v1/v2
vocabularies retain their original behavior when loaded from existing checkpoints.
This remains a code-point tokenizer, not a learned subword tokenizer.
"""
from __future__ import annotations

import unicodedata


class UnicodeTokenizer:
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, characters: list[str], include_eos: bool = True, normalize_nfc: bool = True):
        self.normalize_nfc = normalize_nfc
        source = [unicodedata.normalize("NFC", ch) if normalize_nfc else ch for ch in characters]
        unique = sorted({ch for ch in source if ch})
        if any(len(ch) != 1 for ch in unique):
            raise ValueError("Tokenizer vocabulary entries must each be one Unicode code point.")
        self.id_to_char = ["", "�"] + unique
        self.char_to_id = {ch: i + 2 for i, ch in enumerate(unique)}
        self.include_eos = include_eos
        self._eos_id = len(self.id_to_char) if include_eos else None
        if include_eos:
            self.id_to_char.append("")

    @classmethod
    def fit(cls, text: str) -> "UnicodeTokenizer":
        normalized = unicodedata.normalize("NFC", text)
        return cls(list(normalized), include_eos=True, normalize_nfc=True)

    @classmethod
    def from_dict(cls, data: dict) -> "UnicodeTokenizer":
        chars = data.get("characters")
        if not isinstance(chars, list) or any(not isinstance(ch, str) or len(ch) != 1 for ch in chars):
            raise ValueError("Invalid serialized Unicode tokenizer vocabulary.")
        tokenizer_type = data.get("type", "unicode_codepoint_v1")
        if tokenizer_type not in {"unicode_codepoint_v1", "unicode_codepoint_v2", "unicode_codepoint_v3"}:
            raise ValueError("Unsupported serialized Unicode tokenizer type.")
        is_v3 = tokenizer_type == "unicode_codepoint_v3"
        tokenizer = cls(
            chars,
            include_eos=(tokenizer_type in {"unicode_codepoint_v2", "unicode_codepoint_v3"}),
            normalize_nfc=is_v3,
        )
        if data.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match its contents.")
        return tokenizer

    def to_dict(self) -> dict:
        chars = self.id_to_char[2:-1] if self.include_eos else self.id_to_char[2:]
        version = "unicode_codepoint_v3" if self.normalize_nfc else (
            "unicode_codepoint_v2" if self.include_eos else "unicode_codepoint_v1"
        )
        return {"type": version, "vocab_size": self.vocab_size, "characters": chars}

    @property
    def eos_id(self) -> int | None:
        return self._eos_id

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_char)

    def encode(self, text: str) -> list[int]:
        if self.normalize_nfc:
            text = unicodedata.normalize("NFC", text)
        return [self.char_to_id.get(ch, self.UNK_ID) for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        chars = []
        for token_id in token_ids:
            idx = int(token_id)
            if idx <= self.PAD_ID or idx == self.eos_id:
                continue
            chars.append(self.id_to_char[idx] if idx < len(self.id_to_char) else "�")
        text = "".join(chars)
        return unicodedata.normalize("NFC", text) if self.normalize_nfc else text


class ByteTokenizer:
    """Legacy byte tokenizer retained only for loading old research checkpoints."""
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        raw = bytes(max(0, min(255, int(token_id))) for token_id in token_ids)
        return raw.decode("utf-8", errors="replace")
