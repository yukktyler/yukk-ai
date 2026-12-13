# YUKK AI bilingual dataset

## Folder layout

- `raw/khmer/`: original Khmer UTF-8 text files.
- `raw/english/`: original English UTF-8 text files.
- `manifest.example.json`: provenance template. Copy it to `manifest.json` and edit it.
- `processed/`: generated train/validation corpora and a provenance report. These generated files are not committed.

## Required provenance

Every manifest document must declare:
- repository-relative file path;
- language (`khmer` or `english`);
- exact license identifier or permission basis;
- source URL or a clear description of original authorship;
- `permission_confirmed: true` only after a human has verified that model training is permitted.

The pipeline does not download datasets or independently verify legal claims. Do not mark a source as permitted merely because it is publicly viewable. Check dataset terms, attribution, redistribution, and model-training restrictions. Do not use private chats, personal data, credentials, or scraped copyrighted books/articles without permission.

## Prepare the corpus

Add at least two distinct documents for each language so each language appears in both splits. Then copy and edit the template:

```bash
cp data/manifest.example.json data/manifest.json
```

Set the actual paths, source, license, and permission flag. Only after verifying permission, set the flag to true. Then run:

```bash
python scripts/prepare_dataset.py --manifest data/manifest.json --output-dir data/processed --validation-ratio 0.1 --seed 42
python scripts/validate_corpus.py --data data/processed/train.txt
python scripts/validate_corpus.py --data data/processed/validation.txt
```

The split is performed by whole document, not by random bytes, to reduce train/validation leakage. Exact duplicate documents are removed by content hash. Review `data/processed/dataset_report.json` and the source text before training.

## Train

```bash
python train.py --data data/processed/train.txt --validation-data data/processed/validation.txt --steps 1000
```

This trains a tiny byte-level language model from random initialization. It is a pipeline smoke-test and research baseline, not a capable assistant. A few text files will not create robust Khmer or English understanding.
