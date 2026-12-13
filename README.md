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
- [x] Bilingual dataset manifest and provenance-aware document-level preparation pipeline
- [ ] Curated, legally usable Khmer + English training corpus
- [x] Initial evaluation scoring and human-reviewed improvement proposals
- [x] Corpus inspection and held-out validation loss during training
- [ ] Larger frozen Khmer + English capability benchmark and instruction-tuning data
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

Add permission-verified source files under `data/raw/khmer/` and `data/raw/english/`, then copy and complete `data/manifest.example.json` as `data/manifest.json`. Prepare and inspect the document-level splits before training:

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json
python scripts/validate_corpus.py --data data/processed/train.txt
python scripts/validate_corpus.py --data data/processed/validation.txt
python train.py --steps 1000 --eval-interval 100
python generate.py --prompt "សួស្តី" --checkpoint checkpoints/latest.pt
```

The starter configuration is intentionally small and CPU-friendly. A free notebook GPU may speed up experiments, but availability and quotas are not guaranteed. Do not upload private conversations, passwords, API keys, or copyrighted corpora without permission.

## Project structure

- `yukk_ai/`: model, configuration, tokenizer, corpus checks, evaluation, and improvement proposals
- `train.py`: training from scratch
- `generate.py`: sampling from a saved checkpoint
- `data/raw/`: user-provided Khmer and English source files (not committed)
- `data/manifest.example.json`: dataset provenance template
- `scripts/prepare_dataset.py`: document-level bilingual dataset preparation
- `tests/`: model, corpus, evaluation, and improvement checks
- `docs/SELF_IMPROVEMENT.md`: safe, human-reviewed improvement workflow

## Important next step

A model trained on a tiny corpus will mostly memorize that corpus. Before expecting helpful answers, we need a substantial, clean, licensed dataset and repeatable evaluation. Training loss alone does not prove reasoning or factual accuracy. The training script now reports both training and held-out validation loss. This is an early diagnostic, not a benchmark against commercial assistants. The improvement module creates proposals for human review; it does not autonomously execute code or deploy changes.

## License

The source code is released under the MIT License. Training data and model checkpoints have their own provenance and licensing requirements; they are not automatically covered by this code license.
