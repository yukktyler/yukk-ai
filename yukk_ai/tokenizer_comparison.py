"""Side-by-side tokenizer diagnostics; this does not change the training pipeline."""
from __future__ import annotations

import unicodedata

from yukk_ai.tokenizer import BPETokenizer, UnicodeTokenizer


def _metrics(tokenizer, text: str) -> dict:
    ids = tokenizer.encode(text)
    unknown = sum(token_id == tokenizer.UNK_ID for token_id in ids)
    decoded = tokenizer.decode(ids)
    normalized_text = unicodedata.normalize("NFC", text)
    return {
        "characters": len(normalized_text),
        "tokens": len(ids),
        "unknown_tokens": unknown,
        "unknown_rate_per_token": unknown / len(ids) if ids else 0.0,
        "unknown_character_rate": unknown / len(normalized_text) if normalized_text else 0.0,
        "round_trip_exact": decoded == normalized_text,
    }


def compare_tokenizers(
    training_text: str,
    evaluation_text: str,
    bpe_vocab_size: int = 512,
    language_evaluations: dict[str, str] | None = None,
) -> dict:
    """Fit both tokenizers on training text only; evaluate overall and optionally by language."""
    if not training_text.strip():
        raise ValueError("Training text cannot be empty.")
    if not evaluation_text:
        raise ValueError("Evaluation text cannot be empty.")
    if language_evaluations is not None:
        invalid = set(language_evaluations) - {"khmer", "english"}
        if invalid:
            raise ValueError(f"Unsupported language evaluation keys: {sorted(invalid)}")
        if any(not isinstance(value, str) or not value for value in language_evaluations.values()):
            raise ValueError("Language evaluation text cannot be empty.")
    codepoint = UnicodeTokenizer.fit(training_text)
    bpe = BPETokenizer.fit(training_text, vocab_size=bpe_vocab_size)
    codepoint_metrics = _metrics(codepoint, evaluation_text)
    bpe_metrics = _metrics(bpe, evaluation_text)
    baseline = codepoint_metrics["tokens"]
    reduction = (baseline - bpe_metrics["tokens"]) / baseline if baseline else 0.0
    language_metrics = {}
    for language, text in sorted((language_evaluations or {}).items()):
        language_metrics[language] = {
            "unicode_codepoint_v3": _metrics(codepoint, text),
            "unicode_bpe_v1": _metrics(bpe, text),
        }
        lang_baseline = language_metrics[language]["unicode_codepoint_v3"]["tokens"]
        lang_bpe = language_metrics[language]["unicode_bpe_v1"]["tokens"]
        language_metrics[language]["bpe_token_count_reduction_vs_codepoint"] = (
            (lang_baseline - lang_bpe) / lang_baseline if lang_baseline else 0.0
        )
    return {
        "training": {
            "unicode_codepoint_v3_vocab_size": codepoint.vocab_size,
            "unicode_bpe_v1_vocab_size": bpe.vocab_size,
            "bpe_merge_count": len(bpe.merges),
            "bpe_requested_vocab_size": bpe_vocab_size,
        },
        "evaluation": {
            "overall": {
                "unicode_codepoint_v3": codepoint_metrics,
                "unicode_bpe_v1": bpe_metrics,
                "bpe_token_count_reduction_vs_codepoint": reduction,
            },
            "by_language": language_metrics,
        },
        "limitations": [
            "Both vocabularies are fitted only on the supplied training text.",
            "Unknown characters are counted as UNK tokens; exact round-trip is false when UNK replaces text.",
            "Token-count reduction is not evidence of better language quality or model accuracy.",
            "Language-specific evaluation text is held out and never used to fit either vocabulary.",
            "The experimental BPE tokenizer is not wired into training or checkpoint generation.",
        ],
    }
