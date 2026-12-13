# YUKK AI: Safe Self-Improvement Architecture

## Goal

Build a research system that measurably improves YUKK AI over time. The system must not claim to outperform ChatGPT, Claude, or Gemini without reproducible, task-matched evaluations.

## What “self-improvement” means

YUKK AI may:
1. Collect opt-in feedback and approved evaluation examples.
2. Identify recurring failures and propose specific improvements.
3. Generate candidate prompts, code patches, or training examples in an isolated workspace.
4. Run unit tests, regression tests, safety checks, and benchmark evaluations.
5. Compare the candidate against the current baseline.
6. Prepare a review report and ask an authorized human to approve promotion.

It must not silently rewrite its own production code, change its own permissions, deploy itself, or train on private user conversations without explicit consent.

## Improvement loop

1. **Observe:** use consented feedback, curated public/licensed data, and test failures.
2. **Diagnose:** group errors by capability (Khmer, English, reasoning, coding, retrieval, tool use).
3. **Propose:** create a versioned candidate change with a clear hypothesis.
4. **Isolate:** run the candidate in a sandbox with no secrets and restricted network access.
5. **Evaluate:** compare against a frozen baseline on the same held-out test set.
6. **Review:** require human approval for code, data, model, or deployment changes.
7. **Promote:** only merge a reviewed candidate; preserve rollback checkpoints.
8. **Monitor:** watch quality, latency, cost, privacy, and safety after release.

## Required safeguards

- Never execute model-generated shell commands or code on the host without sandboxing and explicit authorization.
- Never expose API keys, environment variables, credentials, or private files to training or evaluation prompts.
- Keep training data provenance, license, source, and consent records.
- Separate training, validation, and held-out test sets; never tune against the test set.
- Keep immutable model checkpoints and known-good releases for rollback.
- Require human review before merging or deploying generated changes.
- Log each experiment: dataset version, code commit, configuration, random seed, metrics, and checkpoint hash.
- Do not describe stored conversation history as model training. Memory/retrieval and weight updates are different systems.

## Initial capability priorities

1. Correct Khmer and English text handling.
2. Reliable instruction following and factual calibration.
3. Reproducible reasoning and arithmetic tests.
4. Code generation with tests in a sandbox.
5. Retrieval over user-approved documents with citations.
6. Tool use with explicit permissions and audit logs.
7. Multimodal capabilities only when suitable models and compute are available.

## Honest limits

The current small Transformer is a learning foundation, not a competitive general-purpose assistant. A $0 budget can support software development and occasional small experiments, but free compute is limited and not guaranteed. Training a frontier-scale model requires substantial compute, data, engineering, and evaluation resources.
