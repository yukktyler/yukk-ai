class ByteTokenizer:
    """A tiny deterministic tokenizer with no external vocabulary files.

    Encoding UTF-8 bytes preserves Khmer and English text. The trade-off is
    longer token sequences than a learned subword tokenizer.
    """

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        raw = bytes(max(0, min(255, int(token_id))) for token_id in token_ids)
        return raw.decode("utf-8", errors="replace")
