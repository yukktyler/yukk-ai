"""Side-by-side tokenizer diagnostics; this does not change the training pipeline."""
from __future__ import annotations

from yukk_ai.tokenizer import BPETokenizer, UnicodeTokenizer


def _metrics(tokenizer, text: str) -> dict:
    ids = tokenizer.encode(text)
    unknown = sum(token_id == tokenizer.UNK_ID for token_id in ids)
    return {
        "tokens": len(ids),
        "unknown_tokens": unknown,
        "unknown_rate": unknown / len(ids) if ids else 0.0,
        "round_trip_exact": tokenizer.decode(ids) == text,
    }


def compare_tokenizers(training_text: str, evaluation_text: str, bpe_vocab_size: int = 512) -> dict:
    """Fit both tokenizers on training text only and measure held-out evaluation text."""
    if not training_text.strip():
        raise ValueError("Training text cannot be empty.")
    if not evaluation_text:
        raise ValueError("Evaluation text cannot be empty.")
    codepoint = UnicodeTokenizer.fit(training_text)
    bpe = BPETokenizer.fit(training_text, vocab_size=bpe_vocab_size)
    codepoint_metrics = _metrics(codepoint, evaluation_text)
    bpe_metrics = _metrics(bpe, evaluation_text)
    baseline = codepoint_metrics["tokens"]
    reduction = (baseline - bpe_metrics["tokens"]) / baseline if baseline else 0.0
    return {
        "training": {
            "unicode_codepoint_v3_vocab_size": codepoint.vocab_size,
            "unicode_bpe_v1_vocab_size": bpe.vocab_size,
            "bpe_merge_count": len(bpe.merges),
            "bpe_requested_vocab_size": bpe_vocab_size,
        },
        "evaluation": {
            "unicode_codepoint_v3": codepoint_metrics,
            "unicode_bpe_v1": bpe_metrics,
            "bpe_token_count_reduction_vs_codepoint": reduction,
        },
        "limitations": [
            "Both vocabularies are fitted only on the supplied training text.",
            "Unknown characters are counted as UNK tokens; exact round-trip is false when UNK replaces text.",
            "Token-count reduction is not evidence of better language quality or model accuracy.",
            "The experimental BPE tokenizer is not wired into training or checkpoint generation.",
        ],
    }
