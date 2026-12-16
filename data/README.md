# YUKK AI datasets

## Dataset contents (v1 + v2)

The repository includes an original, small seed set created specifically for the YUKK AI project:

- `raw/khmer/khmer-v1-foundations.txt`
- `raw/khmer/khmer-v1-practical.txt`
- `raw/english/english-v1-foundations.txt`
- `raw/english/english-v1-practical.txt`
- `manifest.json`: source, language, permission basis, and document metadata.
- `instructions.jsonl`: 56 bilingual instruction/response examples (28 per language).
- `benchmark.jsonl`: 28 regression cases (14 per language) across math, translation, reasoning, logic, science, computing, safety, writing, and everyday tasks.

## Dataset v2 expansion

Dataset v2 adds four original UTF-8 corpus documents (two per language), taking the manifest to 8 documents total. It also adds 40 original instruction/response examples, bringing `instructions.jsonl` to 56 examples (28 Khmer and 28 English), and 20 new benchmark cases, bringing `benchmark.jsonl` to 28 cases (14 per language). The new instruction and benchmark records are marked `review_status: pending`. The earlier v1 records have no review approval metadata and are therefore also treated as unapproved by the audit.

All v2 text was generated specifically for this project; no third-party text was scraped. Metadata records the requester-authorized project use. This is not an independent legal review. Have a human reviewer verify accuracy, natural Khmer, expected answers, and permission basis before changing any record to `review_status: approved`.


The seed text is original project-generated material, not scraped third-party text. Its metadata records that it was created for this project and authorized for project use by the requester. Review the contents and metadata before training. This small seed dataset is only a pipeline starter; it is not enough to create a capable general-purpose assistant.

## Bilingual language-model corpus

- `raw/khmer/`: original Khmer UTF-8 text files.
- `raw/english/`: original English UTF-8 text files.
- `manifest.example.json`: provenance template for future sources.
- `processed/`: generated combined `train.txt` / `validation.txt`, language-specific `train-khmer.txt`, `train-english.txt`, `validation-khmer.txt`, `validation-english.txt`, and the provenance report.

Every future source must declare its language, exact license or permission basis, source, and `permission_confirmed: true` only after a human verifies model-training permission. The pipeline checks declared metadata and file handling; it cannot independently verify legal claims or factual quality. Do not use private chats, personal data, credentials, or copyrighted material without appropriate permission.

## Prepare the v1+v2 base corpus

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json
python scripts/validate_corpus.py --data data/processed/train.txt
python scripts/validate_corpus.py --data data/processed/validation.txt
```

The split is global source-group-level: documents sharing the same declared source stay together across both languages, and both Khmer and English must appear in train and validation. The current manifest has two global source groups (v1 and v2), each containing both languages, so one complete group is held out. This produces two training documents and two validation documents per language (50% validation), even though the requested default ratio is 10%. The report records the actual ratio and confirms zero source-group overlap. This is still a tiny smoke-test dataset, not a statistically robust corpus.

## Prepare bilingual instruction / response data

```bash
python scripts/prepare_instructions.py --manifest data/instructions.jsonl
```

The loader checks unique IDs, language, required text, declared source/license metadata, and explicit permission. It removes duplicate instruction/response pairs and creates deterministic language-aware splits. The combined v1+v2 set contains 28 examples per language, yielding 25 training and 3 validation examples per language with the default 10% split.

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

The benchmark is an exact-match regression check. The 28 starter cases remain a small regression set, not a broad capability evaluation. Independently review the expected answers and expand coverage before comparing releases.

Never train on private conversations or personal data without explicit informed consent and a clear data-governance plan.

## Compare tokenizers on held-out language splits

After preparing the dataset, compare the production code-point tokenizer with the experimental BPE tokenizer. Both vocabularies are fitted only on the combined training split; the language-specific validation files are used only for evaluation.

```bash
python scripts/compare_tokenizers.py \
  --train-text data/processed/train.txt \
  --evaluation-text data/processed/validation.txt \
  --evaluation-khmer data/processed/validation-khmer.txt \
  --evaluation-english data/processed/validation-english.txt \
  --bpe-vocab-size 512 \
  --report reports/tokenizer_comparison.json
```

Token compression is a tokenizer-efficiency diagnostic, not proof of better Khmer or English generation quality. Do not replace the production tokenizer based on token counts alone.
