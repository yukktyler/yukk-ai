# YUKK AI datasets

## Bilingual language-model corpus

- `raw/khmer/`: original Khmer UTF-8 text files.
- `raw/english/`: original English UTF-8 text files.
- `manifest.example.json`: provenance template. Copy it to `manifest.json` and edit it.
- `processed/`: generated train/validation corpora and provenance report.

Every source must declare its language, exact license or permission basis, source, and `permission_confirmed: true` only after a human verifies model-training permission. The pipeline does not independently verify legal claims. Do not use private chats, personal data, credentials, or copyrighted material without permission.

## Instruction / response dataset

Copy `instructions.example.jsonl` to `instructions.jsonl`. Each line must be one JSON object with:
- `id`: unique human-readable example ID;
- `language`: `khmer` or `english`;
- `instruction` and `response`: non-empty text;
- `source`: URL or clear authorship description;
- `license`: verified license identifier or permission basis;
- `permission_confirmed`: set to true only after verifying permission for model training.

The example file contains placeholders and false permission flags. Replace every placeholder and verify permissions before preparing data. At least two distinct examples per language are required so both languages occur in train and validation splits. Duplicate instruction/response pairs are removed.

Prepare the instruction dataset:

```bash
cp data/instructions.example.jsonl data/instructions.jsonl
python scripts/prepare_instructions.py --manifest data/instructions.jsonl --output-dir data/instructions_processed
```

Run response-only supervised fine-tuning after preparing an approved dataset:

```bash
python train_sft.py --train-data data/instructions_processed/train.jsonl --validation-data data/instructions_processed/validation.jsonl --steps 500
```

The SFT script starts a new model from random initialization in this starter version; it does not yet load and continue from a pretrained language-model checkpoint. It masks prompt tokens from the loss and trains on response tokens only. The current byte tokenizer and 128-token context are intentionally small research settings. Long examples may be truncated; keep examples concise and inspect them. A successful run does not prove useful reasoning, factual accuracy, or commercial-model-level capability.

Never train on private conversations or personal data without explicit informed consent and a clear data-governance plan.
