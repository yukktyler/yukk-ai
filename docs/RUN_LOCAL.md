# Run YUKK AI locally

Requirements: Python 3.10+ and the dependencies in requirements.txt.

Start from the repository root:

    pip install -r requirements.txt
    python -m yukk_ai.server

Open http://127.0.0.1:8000. API endpoints:

- GET /api/health reports whether trained weights are loaded.
- POST /api/chat accepts JSON with message and optional language (khmer or english).

The GitHub Pages frontend also has a static retrieval fallback that loads `data/instructions.jsonl`, so the deployed static page can answer only by matching its small seed examples even when no Python API is connected. The runtime looks for `checkpoints/yukk_sft_best.pt` by default. Set `YUKK_CHECKPOINT` to another compatible checkpoint. Without a checkpoint, the app uses retrieval over the small instruction dataset. Retrieval is not generative AI and is clearly labeled in the UI and health response.

## Safety

The server binds to localhost by default. Do not expose it publicly without authentication, HTTPS, request limits, and security review. Chat messages are not persisted. Access logs are disabled unless `YUKK_ACCESS_LOG=1`. Do not submit secrets or private personal data.

## Training

Training requires **both** gates to pass:

1. Every instruction example must be approved with reviewer evidence, and the dataset quality audit must report training readiness.
2. Every benchmark case must be approved with reviewer evidence, and the benchmark-independence audit must have no unresolved candidate overlaps.

Run the checks before training:

    python scripts/audit_dataset.py
    python scripts/verify_training_gate.py

The manual GitHub Actions workflow `YUKK AI gated training` enforces these checks before pretraining or fine-tuning. The current repository has 56 instruction examples marked approved (28 Khmer and 28 English), but benchmark cases `b02`, `b04`, and `b06` remain pending independent human review. Therefore the full training gate is **not currently satisfied**. Do not approve those cases automatically or launch production training until a qualified human has reviewed them and the independence gate passes.

A previous experimental training run produced checkpoint artifacts, but its benchmark score was 0/28 and generative inference remains disabled by default. Successful workflow execution is not evidence of useful model quality. Checkpoint artifacts are temporary workflow outputs, not files guaranteed to exist in a fresh clone.
