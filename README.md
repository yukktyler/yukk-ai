# YUKK AI

**A personal AI model built from scratch — starting with a small, transparent research model.**

YUKK AI is designed to grow into a Khmer- and English-capable assistant across web, iPhone/iPad, and desktop. Its core model will be implemented and trained from randomly initialized weights. It will not depend on a hosted AI API as its brain.

## Reality check

A capable general-purpose assistant comparable to large commercial models cannot be trained for $0: training data, compute, evaluation, and ongoing hosting all have real costs. This repository starts with a small GPT-style language model so the architecture, tokenizer, training loop, checkpoints, and inference are ours. The first model is an educational baseline, not yet a useful ChatGPT replacement.

## Current milestone: Foundation

- [x] Custom UTF-8 byte tokenizer (handles Khmer and English without an external tokenizer)
- [x] Decoder-only Transformer with causal self-attention
- [x] Training loop from random initialization
- [x] Checkpoint save/load and text generation
- [ ] Curated, legally usable Khmer + English training corpus
- [ ] Evaluation suite and instruction-tuning data
- [ ] Conversation memory and safe tool layer
- [ ] Web, mobile, desktop, and voice interfaces

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put plain-text training material that you have permission to use in `data/train.txt`. Then run:

```bash
python train.py --steps 1000
python generate.py --prompt "សួស្តី" --checkpoint checkpoints/latest.pt
```

The starter configuration is intentionally small and CPU-friendly. A free notebook GPU may speed up experiments, but availability and quotas are not guaranteed. Do not upload private conversations, passwords, API keys, or copyrighted corpora without permission.

## Project structure

- `yukk_ai/`: model, configuration, and tokenizer
- `train.py`: training from scratch
- `generate.py`: sampling from a saved checkpoint
- `data/`: user-provided training corpus (not committed)
- `tests/`: basic model checks

## Important next step

A model trained on a tiny corpus will mostly memorize that corpus. Before expecting helpful answers, we need a substantial, clean, licensed dataset and repeatable evaluation. Training loss alone does not prove reasoning or factual accuracy.

## License

The source code is released under the MIT License. Training data and model checkpoints have their own provenance and licensing requirements; they are not automatically covered by this code license.
