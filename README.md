# YUKK AI

**A personal AI model built from scratch — starting with a small, transparent research model.**

YUKK AI is designed to grow into a Khmer- and English-capable assistant across web, iPhone/iPad, and desktop. Its Transformer architecture and training pipeline are implemented, and an initial small training run produced checkpoint artifacts. That run scored 0/28 on the starter benchmark, so generative inference remains disabled by default. It does not depend on a hosted AI API as its brain.

See [MODEL_CARD.md](MODEL_CARD.md) for the verified model status and limitations.

## Reality check

A capable general-purpose assistant comparable to large commercial models cannot be trained for $0: training data, compute, evaluation, and ongoing hosting all have real costs. This repository starts with a small GPT-style language model so the architecture, tokenizer, training loop, checkpoints, and inference are ours. The first model is an educational baseline, not yet a useful ChatGPT replacement.

## Current milestone: Foundation

- [x] Corpus-fitted Unicode code-point tokenizer v3 with NFC normalization and explicit EOS response boundary (starter tokenizer, not subword; legacy checkpoints remain readable)
- [x] Decoder-only Transformer with causal self-attention
- [x] Language-model training from random initialization
- [x] Checkpoint save/load and text generation
- [x] Bilingual corpus manifest and provenance-aware preparation
- [x] Bilingual instruction/response validation and preparation
- [x] Required topic category metadata for instruction examples and category coverage reporting
- [x] Response-only SFT loss masking
- [x] SFT initialization from a compatible pretrained checkpoint
- [x] Human-reviewed improvement proposal workflow
- [x] Original Khmer + English seed corpus v1 and v2 with provenance manifest
- [x] Bilingual instruction/response seed set v1+v2 (56 examples: 28 per language)
- [x] Bilingual regression benchmark v1+v2 (28 cases: 14 per language)
- [x] Automated bilingual dataset quality/readiness audit
- [x] Human review workflow and separate training/benchmark approval gates
- [x] Initial human-review metadata gate for seed corpus and benchmark
- [x] Minimal local HTTP chat API and responsive Khmer-English web chat preview
- [x] Honest health endpoint distinguishes retrieval preview from trained Transformer
- [x] Installable PWA shell with offline UI caching (API responses are never cached)
- [x] Manual training pipeline with explicit dataset review gates
- [x] Pretraining plateau learning-rate scheduling, early stopping, and resumable scheduler state
- [ ] Conversation memory and authenticated safe tool layer
- [ ] Hosted backend, mobile, desktop, and voice interfaces

## Dataset quality dashboard

Open the [read-only Dataset Quality Dashboard](dashboard.html) for bilingual counts, category distribution, review status, provenance metadata coverage, and readiness checks. It does not approve records or write to training data.

## Review the bilingual dataset

Open the [Human review desk](review.html) to inspect instruction/response examples and benchmark cases separately. Decisions are saved in the current browser and exported as JSONL; nothing is silently approved or uploaded. Independently verify correctness, Khmer/English quality, safety, and source permissions before approving. Replace the matching files in the repository with the reviewed exports, then run `python scripts/audit_dataset.py` and confirm both readiness gates before training. See [docs/DATA_REVIEW.md](docs/DATA_REVIEW.md) and the [Khmer-English dataset expansion plan](docs/DATASET_EXPANSION_PLAN.md).

**Current review hold:** all 56 instruction examples are marked approved. Three benchmark cases (`b02`, `b04`, `b06`) were rewritten to remove detected SFT overlap and are deliberately marked `pending`; they must be independently reviewed and re-approved before the gated training workflow can run. The latest lexical independence audit reports zero remaining overlap candidates, but this heuristic is not proof of independence.

## Experimental tokenizer research

An isolated `unicode_bpe_v1` tokenizer is available for research comparison with the stable NFC code-point tokenizer. It is not enabled in pretraining, SFT, checkpoint loading, or generation. Compare token counts and held-out unknown-token rates using separate training and evaluation text files:

```bash
python scripts/compare_tokenizers.py \
  --train-text data/processed/train.txt \
  --evaluation-text data/processed/validation.txt \
  --evaluation-khmer data/processed/validation-khmer.txt \
  --evaluation-english data/processed/validation-english.txt \
  --bpe-vocab-size 512 \
  --report reports/tokenizer_comparison.json
```

Both vocabularies are fitted only on the training split. Token-count reduction is a tokenizer efficiency diagnostic, not evidence of better language quality or benchmark accuracy. Do not switch production checkpoints to BPE until compatibility, bilingual held-out coverage, and benchmark quality are independently validated.

## Run the YUKK AI chat preview

The responsive chat interface is deployed on GitHub Pages and includes a PWA manifest, app icon, and offline shell caching for supported browsers. The offline mode preserves the interface and may use cached static data; it does not make the trained model available offline. iOS installation and offline behavior depend on Safari's current PWA support and storage policies. It uses a limited static retrieval fallback over the seed examples, so it can return matching stored answers without a backend; this is not generative AI. For local Transformer inference, run `python -m yukk_ai.server` and connect the UI to the API URL. GitHub Pages cannot run the Python/PyTorch model server. See [docs/RUN_LOCAL.md](docs/RUN_LOCAL.md).

## Setup

Python 3.10+:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Stage 1 — Pretrain the base language model

Dataset v1+v2 is included under `data/raw/khmer/` and `data/raw/english/`: 8 original project-generated documents (4 per language), described in `data/manifest.json`. Review the text and provenance before training. This remains a small seed corpus, not a broad language dataset.

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json
python scripts/validate_corpus.py --data data/processed/train.txt
python scripts/validate_corpus.py --data data/processed/validation.txt
python train.py --steps 1000 --eval-interval 100
```

This creates `checkpoints/latest.pt` and `checkpoints/best.pt` (lowest observed validation loss). Pretraining now uses a validation-loss `ReduceLROnPlateau` scheduler and early stopping; defaults are `--scheduler-patience 2`, `--early-stopping-patience 10`, and `--min-delta 0.005`. Each evaluation saves the latest model, optimizer, scheduler, and early-stopping state, so an interrupted run can continue with `python train.py --steps 1000 --resume checkpoints/latest.pt`. The `--steps` value is the maximum number of additional steps, and training may stop earlier when validation loss does not improve. The CPU end-to-end smoke test verifies that a checkpoint can resume with its scheduler state.

## Stage 2 — Prepare bilingual instruction data

Dataset v1+v2 includes 56 original bilingual instruction/response examples in `data/instructions.jsonl` (28 per language). The current committed dataset marks all 56 instruction examples `review_status: approved`; preserve their review metadata when editing or exporting. For future additions, verify permission and source metadata and obtain an actual human review before approval. Each instruction row now includes a topic `category`; the audit reports category coverage so expansion can target weak areas. Each language needs at least two distinct examples for splitting. The three held-out benchmark cases `b02`, `b04`, and `b06` remain pending re-review and must not be copied into training data. See [docs/benchmark-review.md](docs/benchmark-review.md).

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

SFT loads the base checkpoint and verifies that its model configuration matches. It masks prompt tokens from the loss and trains on response tokens only. If no base checkpoint exists, explicitly use `--pretrained-checkpoint ""` to start from random weights; this is not recommended as a substitute for pretraining. The Unicode code-point tokenizer v3 is fitted only on the training split (not validation or benchmark data), normalizes input to Unicode NFC, and reserves a dedicated EOS token for response termination. Legacy v1/v2 checkpoints retain their original tokenizer behavior. The 256-token context is still starter-scale. Unknown code points map to UNK; keep examples within the context window. The script reports validation loss, stores training provenance, and writes both the final checkpoint and `checkpoints/yukk_sft_best.pt` (lowest validation loss).

Generate from the fine-tuned checkpoint:

```bash
python generate.py --checkpoint checkpoints/yukk_sft.pt --prompt "### Instruction (english)"
```

## Frozen bilingual benchmark

A starter set of 28 bilingual benchmark cases is included at `data/benchmark.jsonl` (14 per language). V2 additions are marked `review_status: pending`; independently review every expected answer. Review expected answers independently and keep benchmark cases separate from training data. Add more cases before treating scores as meaningful.

```bash
python evaluate_benchmark.py --checkpoint checkpoints/yukk_sft_best.pt --data data/benchmark.jsonl --report reports/benchmark.json
```

The runner reports exact-match accuracy overall, by language, and by category, plus per-case outputs. Exact match is intentionally strict and is only a small regression benchmark—not a measure of general intelligence. Do not treat scores on placeholder or tiny datasets as evidence of broad capability.

## Bilingual dataset collection

See [the dataset collection guide](docs/DATASET_COLLECTION.md) and [the draft JSON Schema](schemas/instruction-draft.schema.json). Incoming batches can be validated and safely appended with `python scripts/collect_instruction_drafts.py --input incoming/batch.jsonl --output data/instructions_drafts.jsonl`. The intake process is pending-only and never writes to the approved training manifest or benchmark.

## Pending dataset drafts (separate from training)

New examples can be collected in a separate JSONL file and audited without touching the approved training manifest. Every draft must remain `review_status: pending`, include provenance/license/permission fields, use a canonical category, and must not carry reviewer approval metadata. The audit checks duplicate IDs/content and exact prompt collisions against the frozen benchmark. It never approves drafts or makes them training-eligible.

```bash
python scripts/audit_instruction_drafts.py --drafts data/instructions_drafts.jsonl
```

Only after a real independent human review should selected records be exported through the Review Desk into the approved manifest with truthful review metadata.

## Dataset quality and human review

Run the structural and readiness audit before expanding or training on data:

```bash
python scripts/audit_dataset.py
```

The report is written to `reports/data_quality.json`. It checks bilingual counts, instruction category distribution overall and separately by language, benchmark category coverage, duplicate benchmark prompts, explicit review status, and review evidence (a named reviewer plus a valid ISO-8601 `reviewed_at` timestamp for every approved row). The current committed dataset has 56 approved instruction examples, 25 approved benchmark cases, and 3 benchmark cases (`b02`, `b04`, `b06`) pending re-review. These approval fields are declared metadata: the audit cannot verify factual truth, legal permissions, or whether a human review was genuinely performed. See `docs/DATA_REVIEW.md` and `docs/benchmark-review.md` before changing review decisions. The manual `YUKK AI gated training` GitHub Actions workflow refuses to train until both data gates pass; it then pretrains, fine-tunes, runs the benchmark, and uploads checkpoint artifacts. The initial EOS-enabled run completed 1,000 pretraining steps and 500 SFT steps and produced checkpoint artifacts, but scored 0/28 exact matches (0%). Therefore the runtime keeps generative inference disabled by default and uses the retrieval preview. This small benchmark is only a regression check, not a general intelligence score.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

GitHub Actions runs the test suite on pushes and pull requests to `main`.

## Project structure

- `yukk_ai/`: model, configuration, tokenizer, dataset, instruction and evaluation utilities
- `train.py`: resumable next-token language-model pretraining with validation scheduling, early stopping, and best-checkpoint tracking
- `train_sft.py`: response-only supervised fine-tuning from a compatible checkpoint
- `generate.py`: text generation from a saved checkpoint
- `yukk_ai/assistant.py` and `yukk_ai/server.py`: local chat runtime and HTTP API
- `index.html`: responsive bilingual chat interface
- `.github/workflows/train-model.yml`: gated manual training and evaluation workflow
- `evaluate_benchmark.py`: frozen bilingual exact-match regression benchmark
- `data/raw/`: original bilingual seed corpus v1 and v2 (8 documents)
- `data/manifest.json`: corpus provenance metadata
- `data/instructions.jsonl`: bilingual instruction/response seed data (56 examples)
- `data/benchmark.jsonl`: bilingual regression benchmark (28 cases)
- `yukk_ai/data_quality.py` and `scripts/audit_dataset.py`: dataset audit and readiness report
- `docs/DATA_REVIEW.md`: manual review checklist and approval policy
- `scripts/`: data preparation and validation tools
- `tests/`: automated tests
- `docs/SELF_IMPROVEMENT.md`: safe, human-reviewed improvement workflow

## Limitations and data safety

A tiny corpus will mostly be memorized. Training loss alone does not prove reasoning or factual accuracy. The improvement module creates proposals for human review; it does not autonomously execute code or deploy changes. Dataset scripts validate declared metadata and file handling, not the legal accuracy of license claims or factual quality. Do not upload private conversations, personal data, credentials, or copyrighted content without appropriate permission and informed consent.

The source code is MIT-licensed. Training data and model checkpoints have separate provenance and licensing requirements.
