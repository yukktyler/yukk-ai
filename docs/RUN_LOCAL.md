# Run YUKK AI locally

Requirements: Python 3.10+ and the dependencies in requirements.txt.

Start from the repository root:

    pip install -r requirements.txt
    python -m yukk_ai.server

Open http://127.0.0.1:8000. API endpoints:

- GET /api/health reports whether trained weights are loaded.
- POST /api/chat accepts JSON with message and optional language (khmer or english).

The GitHub Pages frontend also has a static retrieval fallback that loads data/instructions.jsonl, so the deployed static page can answer only by matching its small seed examples even when no Python API is connected. The runtime looks for checkpoints/yukk_sft_best.pt by default. Set YUKK_CHECKPOINT to another compatible checkpoint. Without a checkpoint, the app uses retrieval over the small instruction dataset. Retrieval is not generative AI and is clearly labeled in the UI and health response.

## Safety

The server binds to localhost by default. Do not expose it publicly without authentication, HTTPS, request limits, and security review. Chat messages are not persisted. Access logs are disabled unless YUKK_ACCESS_LOG=1. Do not submit secrets or private personal data.

## Training

Training is blocked until every instruction and benchmark entry has explicit review_status=approved and the dataset audit passes. Run scripts/audit_dataset.py to inspect reports/data_quality.json. The manual GitHub Actions workflow YUKK AI gated training enforces the gate, pretrains, fine-tunes, benchmarks, and uploads checkpoints as an artifact. Current seed data is not yet approved; no trained checkpoint is included.
