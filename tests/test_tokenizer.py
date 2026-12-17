"""Regression tests for stable Khmer-English Unicode tokenization."""
import unicodedata

from yukk_ai.tokenizer import UnicodeTokenizer


def test_v3_normalizes_canonically_equivalent_text():
    composed = "Café"
    decomposed = unicodedata.normalize("NFD", composed)
    tokenizer = UnicodeTokenizer.fit(composed)

    assert tokenizer.encode(composed) == tokenizer.encode(decomposed)
    assert tokenizer.decode(tokenizer.encode(decomposed)) == composed


def test_v3_round_trips_khmer_and_english_text():
    sample = "សួស្តី Khmer — ភាសាខ្មែរ"
    tokenizer = UnicodeTokenizer.fit(sample)

    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_v3_maps_unseen_codepoints_to_unknown_token():
    tokenizer = UnicodeTokenizer.fit("Hello")

    assert tokenizer.encode("Hello🙂")[-1] == tokenizer.UNK_ID


def test_v3_serialization_preserves_normalization_contract():
    tokenizer = UnicodeTokenizer.fit("សួស្តី Café")
    restored = UnicodeTokenizer.from_dict(tokenizer.to_dict())

    assert restored.to_dict()["type"] == "unicode_codepoint_v3"
    assert restored.encode("Cafe\u0301") == restored.encode("Café")
    assert restored.decode(restored.encode("សួស្តី")) == "សួស្តី"
