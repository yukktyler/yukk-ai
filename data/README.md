# YUKK AI datasets

## Bilingual language-model corpus

- `raw/khmer/`: original Khmer UTF-8 text files.
- `raw/english/`: original English UTF-8 text files.
- `manifest.example.json`: provenance template. Copy it to `manifest.json` and edit it.
- `processed/`: generated train/validation corpora and provenance report.

Every source must declare its language, exact license or permission basis, source, and `permission_confirmed: true` only after a human verifies model-training permission. The pipeline does not independently verify legal claims. Do not use private chats, personal data, credentials, or copyrighted material without permission.

## Instruction / response dataset

Copy `instructions.example.jsonl` to `instructions.jsonl`. Each JSONL row requires:
- `id`, `language` (`khmer` or `english`);
- non-empty `instruction` and `response`;
- `source` and verified `license`;
- `permission_confirmed: true` only after human verification.

The example file contains placeholders and false permission flags. Replace all placeholders and verify rights before preparation. Each language needs at least two distinct examples. Duplicate instruction/response pairs are removed and splits are deterministic.

```bash
cp data/instructions.example.jsonl data/instructions.jsonl
python scripts/prepare_instructions.py --manifest data/instructions.jsonl
```

## Training sequence

First pretrain the base model from the approved language corpus:

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json
python train.py --steps 1000
```

Then fine-tune that checkpoint on approved instruction examples:

```bash
python train_sft.py --pretrained-checkpoint checkpoints/latest.pt --steps 500
```

The SFT script now loads the pretrained checkpoint and checks its configuration. It masks prompt tokens from loss and optimizes response tokens. If the checkpoint is missing, training stops; to deliberately start from random weights, pass `--pretrained-checkpoint ""`.

The byte tokenizer and 128-token context are intentionally small research settings. Prompts are truncated from the left when necessary to preserve response tokens; long responses are truncated at the context limit. Inspect examples before training. Validation loss is a diagnostic, not proof of reasoning or factual correctness.

Never train on private conversations or personal data without explicit informed consent and a clear data-governance plan.
