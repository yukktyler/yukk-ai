# Benchmark independence and overlap audit

The benchmark is held out from gradient updates and tokenizer vocabulary fitting.
That alone does not guarantee independence: benchmark prompts may paraphrase
instruction examples, or expected answers may already occur in SFT responses.

Run:

```bash
python scripts/audit_benchmark_leakage.py
```

The report is written to `reports/benchmark_leakage.json`. It flags same-language
prompt overlap and expected-answer overlap for manual review. It does not delete,
rewrite, or reject any case. Lexical similarity is only a triage signal: Khmer
word segmentation is not performed, and both false positives and false negatives
are possible.

For each flagged pair, a human should decide whether the benchmark tests the same
underlying fact or skill as a training example. If so, replace the benchmark case
with an independently authored case and verify its expected answer separately.
Keep benchmark cases out of training and tokenizer fitting.

A report with no flags is not proof of independence. A flagged report is not proof
of contamination. Always preserve the benchmark version and record any approved
changes before comparing model runs.

## Reading evaluation metrics

Run the frozen benchmark evaluator with:

```bash
python evaluate_benchmark.py --checkpoint checkpoints/yukk_sft_best.pt
```

The summary reports separate groups for each language, each category, each
`review:<status>` group, and `overall`. The overall group includes every case
passed to the evaluator; it is not a substitute for inspecting review status.
Check `review:approved`, `review:pending`, and `review:unspecified` separately
before interpreting a result. Exact match is the strict pass metric.
Unicode-normalized exact match and character F1 are diagnostics, not semantic
correctness measures. Empty-output counts/rates are reported to make silent or
empty generations visible. An empty input to the summary helper yields an empty
summary rather than fabricated zero-denominator metrics.

The JSONL loader skips blank lines but reports malformed JSON and non-object rows
with their source line number. It also validates the optional `review_status` field
as a string from `approved`, `pending`, `rejected`, and `unspecified`; a missing
field is reported as `unspecified` during evaluation. Non-string values (including
null, numbers, arrays, and objects) and unknown strings fail closed with a
line-numbered validation error instead of raising an incidental type error or
creating an unexpected review group. These checks validate structure, not whether
a human review genuinely occurred. Regression tests cover null, numeric, boolean,
array, and object values, as well as every documented string status, so malformed
metadata fails with a source line number instead of an incidental exception.

Review metadata is not proof that a human review actually occurred. Never change
a pending record to approved merely to make an evaluation or training gate pass.

## Training gate behavior

The manual training workflow also runs this audit before allocating CPU time. If
any candidate pairs are flagged, training stops and writes both audit reports.
Review the listed benchmark and instruction IDs manually. Replace cases that
test the same prompt/fact/skill as training examples; for a flagged pair that is
genuinely independent, record the rationale in the review notes and adjust the
audit threshold only with a documented reason. Do not simply delete flags or
mark a case approved to bypass the gate. Once the report has no unresolved
candidates, the training workflow can proceed.

The review-status loader regression tests write actual JSONL line terminators. Keep
fixture strings as newline escapes in Python source (`\\n`), not escaped literal
backslash-plus-`n` text (`\\\\n`); the latter makes a valid JSON object appear to
have trailing data and tests the wrong parser behavior.
