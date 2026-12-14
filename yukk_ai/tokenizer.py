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



class BPETokenizer:
    """Experimental NFC-normalized character BPE tokenizer; independent of legacy checkpoints."""
    PAD_ID = 0
    UNK_ID = 1
    TYPE = "unicode_bpe_v1"

    def __init__(self, characters: list[str], merges: list[tuple[str, str]], include_eos: bool = True):
        self.characters = list(characters)
        raw_merges = list(merges)
        if any(
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(not isinstance(token, str) for token in pair)
            for pair in raw_merges
        ):
            raise ValueError("Each BPE merge must contain exactly two string tokens.")
        self.merges = [tuple(pair) for pair in raw_merges]
        self.include_eos = include_eos
        if any(not isinstance(ch, str) or len(ch) != 1 for ch in self.characters):
            raise ValueError("BPE base vocabulary must contain single Unicode code points.")
        if len(set(self.characters)) != len(self.characters):
            raise ValueError("BPE base vocabulary contains duplicates.")
        self.tokens = ["", "�"] + self.characters
        self.token_to_id = {token: index + 2 for index, token in enumerate(self.characters)}
        for pair in self.merges:
            if len(pair) != 2 or pair[0] not in self.token_to_id or pair[1] not in self.token_to_id:
                raise ValueError("BPE merge references a token that has not been defined.")
            merged = pair[0] + pair[1]
            if merged in self.token_to_id:
                raise ValueError("BPE merge creates a duplicate token.")
            self.token_to_id[merged] = len(self.tokens)
            self.tokens.append(merged)
        self.eos_id = len(self.tokens) if include_eos else None
        if include_eos:
            self.tokens.append("")

    @classmethod
    def fit(cls, text: str, vocab_size: int = 512) -> "BPETokenizer":
        import unicodedata
        text = unicodedata.normalize("NFC", text)
        if not text:
            raise ValueError("Cannot fit BPE tokenizer on empty text.")
        if vocab_size < 4:
            raise ValueError("BPE vocab_size must be at least 4.")
        characters = sorted(set(text))
        sequences = [list(text)]
        merges = []
        current_size = len(characters) + 3  # PAD, UNK, EOS
        target_size = max(current_size, vocab_size)
        while current_size < target_size:
            counts = {}
            for sequence in sequences:
                for pair in zip(sequence, sequence[1:]):
                    counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            best_pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if frequency < 2:
                break
            merged = best_pair[0] + best_pair[1]
            sequences = [
                cls._merge_sequence(sequence, best_pair, merged) for sequence in sequences
            ]
            merges.append(best_pair)
            current_size += 1
        return cls(characters, merges, include_eos=True)

    @staticmethod
    def _merge_sequence(sequence: list[str], pair: tuple[str, str], merged: str) -> list[str]:
        result, index = [], 0
        while index < len(sequence):
            if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                result.append(merged)
                index += 2
            else:
                result.append(sequence[index])
                index += 1
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        if data.get("type") != cls.TYPE or not isinstance(data.get("characters"), list) or not isinstance(data.get("merges"), list):
            raise ValueError("Invalid serialized BPE tokenizer.")
        tokenizer = cls(data["characters"], data["merges"], include_eos=True)
        if data.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("BPE tokenizer vocabulary size does not match its contents.")
        return tokenizer

    def to_dict(self) -> dict:
        return {"type": self.TYPE, "vocab_size": self.vocab_size,
                "characters": self.characters, "merges": [list(pair) for pair in self.merges]}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        import unicodedata
        symbols = list(unicodedata.normalize("NFC", text))
        known = set(self.characters)
        symbols = [symbol if symbol in known else None for symbol in symbols]
        for left, right in self.merges:
            merged = left + right
            symbols = self._merge_sequence_with_unknowns(symbols, left, right, merged)
        return [self.token_to_id[symbol] if symbol is not None else self.UNK_ID for symbol in symbols]

    @staticmethod
    def _merge_sequence_with_unknowns(sequence, left, right, merged):
        result, index = [], 0
        while index < len(sequence):
            if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                result.append(merged)
                index += 2
            else:
                result.append(sequence[index])
                index += 1
        return result

    def decode(self, token_ids: list[int]) -> str:
        import unicodedata
        output = []
        for token_id in token_ids:
            index = int(token_id)
            if index <= self.PAD_ID or index == self.eos_id:
                continue
            output.append(self.tokens[index] if 0 <= index < len(self.tokens) else "�")
        return unicodedata.normalize("NFC", "".join(output))
