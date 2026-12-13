# YUKK AI

**A personal AI model built from scratch — starting with a small, transparent research model.**

YUKK AI is designed to grow into a Khmer- and English-capable assistant across web, iPhone/iPad, and desktop. Its core model is implemented and trained from randomly initialized weights. It does not depend on a hosted AI API as its brain.

## Reality check

A capable general-purpose assistant comparable to large commercial models cannot be trained for $0: training data, compute, evaluation, and ongoing hosting all have real costs. This repository starts with a small GPT-style language model so the architecture, tokenizer, training loop, checkpoints, and inference are ours. The first model is an educational baseline, not yet a useful ChatGPT replacement.

## Current milestone: Foundation

- [x] Custom UTF-8 byte tokenizer (handles Khmer and English bytes)
- [x] Decoder-only Transformer with causal self-attention
- [x] Training loop from random initialization
- [x] Checkpoint save/load and text generation
- [x] Bilingual corpus manifest and provenance-aware preparation
- [x] Bilingual instruction/response validation and preparation
- [x] Response-only SFT loss masking for instruction tuning
- [x] Initial evaluation scoring and human-reviewed improvement proposals
- [ ] Curated, legally usable Khmer + English training corpus
- [ ] Larger frozen Khmer + English capability benchmark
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

### Language-model corpus training

Add permission-verified source files under `data/raw/khmer/` and `data/raw/english/`, then copy and complete `data/manifest.example.json` as `data/manifest.json`:

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json
python scripts/validate_corpus.py --data data/processed/train.txt
python scripts/validate_corpus.py --data data/processed/validation.txt
python train.py --steps 1000 --eval-interval 100
```

### Instruction tuning

Copy `data/instructions.example.jsonl` to `data/instructions.jsonl`, replace all placeholders, and verify permission for every source before setting `permission_confirmed` to true:

```bash
python scripts/prepare_instructions.py --manifest data/instructions.jsonl
python train_sft.py --steps 500 --eval-interval 50
```

The instruction SFT stage currently initializes a fresh model rather than loading a pretrained checkpoint. It uses response-only loss masking, but the byte tokenizer and context length are still starter-scale. See [data/README.md](data/README.md) for schema and limitations.

## Project structure

- `yukk_ai/`: model, configuration, tokenizer, dataset and evaluation utilities
- `train.py`: next-token language-model training from random initialization
- `train_sft.py`: response-only supervised fine-tuning
- `generate.py`: text generation from a saved checkpoint
- `data/raw/`: user-provided Khmer and English source files (not committed)
- `data/instructions.example.jsonl`: instruction dataset template with unapproved placeholders
- `scripts/`: corpus and instruction preparation tools
- `tests/`: automated tests
- `docs/SELF_IMPROVEMENT.md`: safe, human-reviewed improvement workflow

## Important limitations

A tiny corpus will mostly be memorized. Training loss alone does not prove reasoning or factual accuracy. The improvement module creates proposals for human review; it does not autonomously execute code or deploy changes. Dataset scripts verify declared metadata and file handling, not the legal accuracy of license claims or the factual quality of content. Do not upload private conversations, passwords, API keys, or copyrighted corpora without permission.

## License

The source code is released under the MIT License. Training data and model checkpoints have their own provenance and licensing requirements; they are not automatically covered by this code license.
