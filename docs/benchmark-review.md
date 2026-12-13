# Benchmark re-review checklist

The training gate intentionally remains closed until the pending benchmark cases below have been checked by a human reviewer. Benchmark examples must stay out of instruction/SFT training data.

## Pending cases

| ID | Language | Category | Review focus |
|---|---|---|---|
| `b02` | English | Translation | Independently verify the Khmer phrase and whether “See you tomorrow.” is a natural, accurate English meaning. |
| `b04` | English | Reasoning | Verify that the answer accurately describes a report with no stated publication date; check that it does not imply the date is unknown outside the report. |
| `b06` | Khmer | Translation | Independently verify the Khmer prompt and whether “See you tomorrow.” is a natural, accurate English meaning. |

## Required review procedure

1. Open the published **YUKK AI / Review** page from the repository's GitHub Pages site.
2. Select **Benchmark / expected answers** and keep **Pending only** selected.
3. Enter the actual reviewer name or identifier.
4. For each pending ID, independently solve the prompt before reading the expected answer. Check factual correctness, language quality, ambiguity, safety, and whether the item is suitable for a held-out evaluation.
5. Add a short review note. Approve only if the case passes every check; otherwise reject it and explain the issue. The Review Desk records the reviewer identifier and review timestamp; the training audit requires both fields on every approved row. Do not approve merely to unlock training.
6. Export the benchmark JSONL and replace `data/benchmark.jsonl` in the repository. Keep benchmark records separate from training data.
7. Run the data audit and training gate again. Training is allowed only when both dataset readiness and benchmark independence checks pass.

## Important

The lexical-overlap audit is a heuristic, not proof that a benchmark is independent. Human review is still required. The automated audit checks that approved rows contain a non-empty reviewer and parseable ISO-8601 `reviewed_at` timestamp, but these metadata are declarations and do not prove that a review occurred or that the answer is correct. Never change a pending record to approved without actually reviewing it.
