# YUKK AI datasets

## Dataset v1 contents

The repository includes an original, small seed set created specifically for the YUKK AI project:

- `raw/khmer/khmer-v1-foundations.txt`
- `raw/khmer/khmer-v1-practical.txt`
- `raw/english/english-v1-foundations.txt`
- `raw/english/english-v1-practical.txt`
- `manifest.json`: source, language, permission basis, and document metadata.
- `instructions.jsonl`: 16 bilingual instruction/response examples (8 per language).
- `benchmark.jsonl`: 8 starter exact-match cases (4 per language).

The seed text is original project-generated material, not scraped third-party text. Its metadata records that it was created for this project and authorized for project use by the requester. Review the contents and metadata before training. This small seed dataset is only a pipeline starter; it is not enough to create a capable general-purpose assistant.

## Bilingual language-model corpus

- `raw/khmer/`: original Khmer UTF-8 text files.
- `raw/english/`: original English UTF-8 text files.
- `manifest.example.json`: provenance template for future sources.
- `processed/`: generated train/validation corpora and provenance report.

Every future source must declare its language, exact license or permission basis, source, and `permission_confirmed: true` only after a human verifies model-training permission. The pipeline checks declared metadata and file handling; it cannot independently verify legal claims or factual quality. Do not use private chats, personal data, credentials, or copyrighted material without appropriate permission.

## Prepare the v1 base corpus

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json
python scripts/validate_corpus.py --data data/processed/train.txt
python scripts/validate_corpus.py --data data/processed/validation.txt
```

The split is document-level and preserves both languages in train and validation sets. Each language currently has only one training document and one validation document, so this is a smoke-test dataset, not a statistically robust corpus.

## Prepare bilingual instruction / response data

```bash
python scripts/prepare_instructions.py --manifest data/instructions.jsonl
```

The loader checks unique IDs, language, required text, declared source/license metadata, and explicit permission. It removes duplicate instruction/response pairs and creates deterministic language-aware splits. The v1 set contains 8 examples per language, yielding 7 training and 1 validation example per language.

## Fine-tuning

After base pretraining has created `checkpoints/latest.pt`:

```bash
python train_sft.py \
  --pretrained-checkpoint checkpoints/latest.pt \
  --train-data data/instructions_processed/train.jsonl \
  --validation-data data/instructions_processed/validation.jsonl \
  --steps 500
```

The SFT trainer masks prompt tokens from loss, evaluates every validation example once, and records dataset fingerprints in checkpoints. The current byte tokenizer and 128-token context are starter-scale; long prompts and responses are truncated. Validation loss is diagnostic, not proof of reasoning or factual correctness.

## Benchmark

```bash
python evaluate_benchmark.py \
  --checkpoint checkpoints/yukk_sft_best.pt \
  --data data/benchmark.jsonl \
  --report reports/benchmark.json
```

The benchmark is an exact-match regression check. The 8 starter cases are too few to support broad capability claims; expand and independently review the test set before comparing releases.

Never train on private conversations or personal data without explicit informed consent and a clear data-governance plan.
