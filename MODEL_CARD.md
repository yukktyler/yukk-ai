# YUKK AI model card

## Current identity

YUKK AI is an in-development, locally owned research project for Khmer and English. It contains a custom decoder-only Transformer, a Unicode code-point tokenizer with an explicit end-of-response token, pretraining and response-only fine-tuning scripts, a retrieval preview, and a small web interface.

## Actual model status (15 December 2026)

- Architecture: decoder-only Transformer, 4 layers, 4 attention heads, 128-dimensional embeddings, 256-code-point context in the latest run.
- Tokenizer: production pipeline remains on corpus-fitted Unicode code-point tokenizer v3, which normalizes input to Unicode NFC; legacy v1/v2 checkpoints preserve their original encoding behavior. The EOS-enabled format uses a dedicated EOS token. An isolated experimental `unicode_bpe_v1` implementation and held-out comparison utility have been added, but BPE is not wired into pretraining, SFT, checkpoint loading, or generation. It must pass independent coverage, compatibility, and quality evaluation before adoption.
- Initial tokenizer study (8 source documents): the source-group-isolated split held out the entire v2 source group and fitted vocabularies only on v1 training text. On 5,472 held-out characters, BPE used 2,711 tokens versus 5,472 code-point tokens (50.46% fewer overall); reductions were 48.94% on Khmer and 51.52% on English. Both tokenizers encountered the same 8 unknown-character occurrences (4 per language), so neither achieved exact round-trip on this holdout. This is a small tokenizer-compression result only, not evidence of better generation or language quality. Keep code-point v3 in production pending larger independent evaluation.
- Latest EOS-enabled training run: GitHub Actions run [49068927424](https://github.com/yukktyler/yukk-ai/actions/runs/49068927424) completed successfully with 1,000 pretraining steps and 500 response-only SFT steps.
- Checkpoints: best.pt, latest.pt, yukk_sft.pt, and yukk_sft_best.pt were uploaded as the yukk-ai-model-checkpoints artifact. The artifact has 30-day retention and is not committed to Git history.
- Data: 56 instruction examples (28 English, 28 Khmer), 8 short source documents, and a separate 28-case benchmark (14 per language).
- Benchmark: 0/28 exact matches (0% overall; 0/14 English and 0/14 Khmer). Generated responses were repetitive or malformed. Pretraining loss decreased from 4.78 to 1.97 while validation loss plateaued around 2.52; SFT training loss decreased to 1.82 while validation loss rose to 2.82, indicating overfitting.
- Runtime: generative inference remains disabled by default. The app uses the retrieval preview until a future checkpoint demonstrates meaningful capability.
- Interpretation: successful execution proves the pipeline ran; it does not prove useful language ability. The tiny corpus is insufficient for broad generalization.

## Unicode tokenizer regression coverage (17 December 2026)\n\nThe test suite now checks canonical-equivalence behavior for NFC/NFD input, Khmer and English round trips, unknown-code-point handling, and serialization compatibility for the stable Unicode code-point v3 tokenizer. These tests protect text handling; they do not measure language understanding or generation quality.\n\n## Training pipeline updates (13 December 2026)

The current development pipeline now uses validation-loss-driven `ReduceLROnPlateau` scheduling and early stopping in both base pretraining and response-only SFT. Pretraining checkpoints preserve model, optimizer, scheduler, data fingerprints, and early-stopping progress so interrupted runs can resume against the exact same train/validation files. The CPU smoke test exercises a synthetic-data run, verifies that a stalled validation metric triggers learning-rate reduction and early stopping, resumes from the saved state, then runs SFT and generation. These are pipeline correctness checks only; they do not change the reported 0/28 benchmark result or establish model quality.

## Intended use

Research, development, pipeline testing, and limited retrieval demonstration in Khmer and English. It is not suitable for unsupervised decisions or high-stakes advice.

## Limitations

The corpus and instruction set are extremely small. More training steps alone cannot create missing knowledge and may simply overfit. The code-point tokenizer is less efficient than a reviewed subword tokenizer. The 28-case exact-match benchmark is a narrow regression check, not a general intelligence score. Do not enable generative inference for end users based on the current run.

## Next research priorities

1. Build a larger, independently reviewed and permission-checked bilingual dataset.
2. Evaluate experimental BPE against code-point v3 on a larger, permission-checked bilingual corpus and held-out text; do not switch checkpoints until quality and compatibility gates pass.
3. Extend training provenance and experiment tracking; the current pretraining and SFT scripts already use validation-driven early stopping and plateau learning-rate scheduling, while the CPU smoke test checks pretraining scheduler restoration.
4. Expand held-out benchmark coverage without leaking benchmark answers into training.
5. Require meaningful bilingual quality thresholds and human evaluation before enabling generative inference.

## Data governance

The repository audit checks metadata and review flags but cannot independently establish legal rights, factual correctness, naturalness, or the quality of a review. Keep benchmark examples separate from training data. Approval metadata is a declaration, not an independent verification of truth or licensing.

## Reproduction

See README.md and docs/RUN_LOCAL.md for setup, gated training, and evaluation. Training artifacts are generated by the manual GitHub Actions workflow and are not stored in Git history.
