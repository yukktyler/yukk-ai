# YUKK AI bilingual dataset expansion plan

## Goal

Grow the instruction dataset from the 56-example seed set into a balanced, diverse Khmer-English training corpus without contaminating the frozen regression benchmark. Expand quality-first; do not optimize for row count alone.

## Non-negotiable data rules

1. Keep training instructions and benchmark cases in separate files and review workflows. Never copy benchmark prompts or expected answers into training data.
2. Every row must carry a stable unique ID, language, category, source/provenance, license or creation basis, explicit permission confirmation, review status, and review evidence when approved. The audit report tracks instruction counts by category as well as by language.
3. Use project-authored examples, user-contributed material with explicit permission, or sources whose license clearly permits the intended reuse. Record the exact source and license. Do not scrape private chats, websites, books, or datasets with unclear rights.
4. New examples start as `pending`. Only a real reviewer may approve them after checking correctness, language quality, safety, ambiguity, and source rights. Metadata is evidence to inspect, not proof that review happened.
5. Preserve the existing benchmark as held-out evaluation. Any benchmark change requires a documented version bump, independent review, and a fresh leakage audit.
6. Keep a source-level split boundary: paraphrases, translations, and near-duplicates from the same source or template must not be split across training and validation.

## Coverage targets for the next training-data version

Build toward at least 300 instruction/response examples, balanced across Khmer and English (within 10 percentage points), with no single category dominating the set.

| Category | Coverage to collect |
|---|---|
| Everyday conversation | Greetings, introductions, polite replies, clarifying questions |
| Khmer-English language | Translation, meaning, spelling, natural phrasing, transliteration |
| General knowledge | Stable, low-risk facts with source notes where factual verification matters |
| Math and reasoning | Arithmetic, units, simple multi-step reasoning, explanation |
| Writing | Summaries, rewriting, short messages, structured notes |
| Learning support | Explain concepts, examples, step-by-step tutoring |
| Digital literacy | Files, browsers, devices, basic troubleshooting |
| Coding | Explain code, small examples, debugging fundamentals |
| Safety and uncertainty | Refuse unsafe requests, state limits, ask for missing context |
| Khmer language quality | Natural Khmer syntax, particles, register, punctuation, Unicode normalization |

The machine-validated category IDs are: `conversation`, `translation`, `general_knowledge`, `math_reasoning`, `reasoning`, `writing`, `learning_support`, `digital_literacy`, `coding`, `safety_uncertainty`, and `khmer_language_quality`. Use these exact IDs in JSONL; the loader rejects unknown values. The human-readable table above describes the intended coverage and may map to more than one ID where appropriate.

Targets are collection goals, not permission to auto-generate and approve data. Review Khmer examples with a fluent Khmer reviewer; bilingual pairs should be checked in both directions for meaning preservation.

## Row authoring checklist

- One clear user request and one useful, self-contained target response.
- Correct language label; do not label a mixed-language response as monolingual.
- Natural, idiomatic language; avoid literal translation when it sounds unnatural.
- No unsupported claims, hidden assumptions, personal data, or secrets.
- No benchmark-derived phrasing or expected answers.
- Source and license/permission fields are complete and auditable.
- Reviewer independently checks the answer before approval and records reviewer plus ISO-8601 timestamp.
- Add adversarial and ambiguous examples only when the intended safe behavior is clear.

## Suggested collection and review loop

1. Draft a small batch (20–30 examples per language) across underrepresented categories.
2. Run structural checks and duplicate/near-duplicate review before human review.
3. Review Khmer and English quality separately; send translations to a second reviewer where possible.
4. Export reviewed JSONL from the Review Desk; retain `pending` for unresolved items.
5. Run `python scripts/audit_dataset.py`, `python scripts/verify_training_gate.py`, and the benchmark-leakage audit. A failed review preflight must leave no training output directory or split files behind. `prepare_instructions()` independently fails closed unless every row is approved and has a non-empty reviewer plus a full timezone-aware ISO-8601 `reviewed_at` timestamp (for example, `2026-12-13T03:39:54.401Z`). Date-only and timezone-naive values are rejected.
6. Inspect the generated reports. Do not train unless both readiness gates pass and the frozen benchmark remains independent.
7. Train a candidate, compare validation loss and per-language/category benchmark results, and keep the prior checkpoint until the candidate demonstrates a reproducible improvement.

## Current hold

The starter set contains 56 approved instruction examples (28 Khmer and 28 English). Benchmark cases `b02`, `b04`, and `b06` are intentionally pending independent human review. Do not approve them by automation or include them in training. The initial model scored 0/28 on the starter benchmark, so more data alone is not evidence of improvement; evaluation and error analysis must guide each expansion.
