# YUKK AI

**A personal AI model built from scratch — starting with a small, transparent research model.**

YUKK AI is designed to grow into a Khmer- and English-capable assistant across web, iPhone/iPad, and desktop. Its core model is implemented and trained from randomly initialized weights. It does not depend on a hosted AI API as its brain.

## Reality check

A capable general-purpose assistant comparable to large commercial models cannot be trained for $0: training data, compute, evaluation, and ongoing hosting all have real costs. This repository starts with a small GPT-style language model so the architecture, tokenizer, training loop, checkpoints, and inference are ours. The first model is an educational baseline, not yet a useful ChatGPT replacement.

## Current milestone: Foundation

- [x] Custom UTF-8 byte tokenizer (handles Khmer and English bytes)
- [x] Decoder-only Transformer with causal self-attention
- [x] Language-model training from random initialization
- [x] Checkpoint save/load and text generation
- [x] Bilingual corpus manifest and provenance-aware preparation
- [x] Bilingual instruction/response validation and preparation
- [x] Response-only SFT loss masking
- [x] SFT initialization from a compatible pretrained checkpoint
- [x] Human-reviewed improvement proposal workflow
- [ ] Curated, legally usable Khmer + English training corpus
- [ ] Frozen bilingual capability benchmark and release evaluation
- [ ] Conversation memory and safe tool layer
- [ ] Web, mobile, desktop, and voice interfaces

## Setup

Python 3.10+:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Stage 1 — Pretrain the base language model

Add permission-verified UTF-8 files under `data/raw/khmer/` and `data/raw/english/`. Copy `data/manifest.example.json` to `data/manifest.json`, replace placeholders, and verify every source's permission for model training.

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json
python scripts/validate_corpus.py --data data/processed/train.txt
python scripts/validate_corpus.py --data data/processed/validation.txt
python train.py --steps 1000 --eval-interval 100
```

This creates `checkpoints/latest.pt` and `checkpoints/best.pt` (lowest observed validation loss). Each evaluation saves the latest state, including optimizer state, so an interrupted run can continue with `python train.py --steps 1000 --resume checkpoints/latest.pt`. The `--steps` value is the number of additional steps.

## Stage 2 — Prepare bilingual instruction data

Copy `data/instructions.example.jsonl` to `data/instructions.jsonl`. Replace all placeholder content and verify source rights before setting `permission_confirmed` to true. You need at least two distinct examples per language for the initial train/validation split.

```bash
python scripts/prepare_instructions.py --manifest data/instructions.jsonl
```

## Stage 3 — Fine-tune the pretrained model

```bash
python train_sft.py \
  --pretrained-checkpoint checkpoints/latest.pt \
  --train-data data/instructions_processed/train.jsonl \
  --validation-data data/instructions_processed/validation.jsonl \
  --steps 500 \
  --checkpoint checkpoints/yukk_sft.pt
```

SFT loads the base checkpoint and verifies that its model configuration matches. It masks prompt tokens from the loss and trains on response tokens only. If no base checkpoint exists, explicitly use `--pretrained-checkpoint ""` to start from random weights; this is not recommended as a substitute for pretraining. The current byte tokenizer and 128-token context are starter-scale, so keep examples short. The script reports validation loss, stores training provenance, and writes both the final checkpoint and `checkpoints/yukk_sft_best.pt` (lowest validation loss).

Generate from the fine-tuned checkpoint:

```bash
python generate.py --checkpoint checkpoints/yukk_sft.pt --prompt "### Instruction (english)\\nExplain what a Transformer is.\\n### Response\\n"
```

## Frozen bilingual benchmark

Create `data/benchmark.jsonl` with one JSON object per line. Each case needs a unique `id`, `language` (`khmer` or `english`), `prompt`, independently verified `expected` answer, and `category`. Keep this test set fixed and separate from training data.

```bash
python evaluate_benchmark.py --checkpoint checkpoints/yukk_sft_best.pt --data data/benchmark.jsonl --report reports/benchmark.json
```

The runner reports exact-match accuracy overall, by language, and by category, plus per-case outputs. Exact match is intentionally strict and is only a small regression benchmark—not a measure of general intelligence. Do not treat scores on placeholder or tiny datasets as evidence of broad capability.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

GitHub Actions runs the test suite on pushes and pull requests to `main`.

## Project structure

- `yukk_ai/`: model, configuration, tokenizer, dataset, instruction and evaluation utilities
- `train.py`: resumable next-token language-model pretraining with best-checkpoint tracking
- `train_sft.py`: response-only supervised fine-tuning from a compatible checkpoint
- `generate.py`: text generation from a saved checkpoint
- `evaluate_benchmark.py`: frozen bilingual exact-match regression benchmark
- `data/raw/`: user-provided source data (not committed)
- `data/instructions.example.jsonl`: unapproved instruction dataset template
- `scripts/`: data preparation and validation tools
- `tests/`: automated tests
- `docs/SELF_IMPROVEMENT.md`: safe, human-reviewed improvement workflow

## Limitations and data safety

A tiny corpus will mostly be memorized. Training loss alone does not prove reasoning or factual accuracy. The improvement module creates proposals for human review; it does not autonomously execute code or deploy changes. Dataset scripts validate declared metadata and file handling, not the legal accuracy of license claims or factual quality. Do not upload private conversations, personal data, credentials, or copyrighted content without appropriate permission and informed consent.

The source code is MIT-licensed. Training data and model checkpoints have separate provenance and licensing requirements.
