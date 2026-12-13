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


## Training gate behavior

The manual training workflow also runs this audit before allocating CPU time. If
any candidate pairs are flagged, training stops and writes both audit reports.
Review the listed benchmark and instruction IDs manually. Replace cases that
test the same prompt/fact/skill as training examples; for a flagged pair that is
genuinely independent, record the rationale in the review notes and adjust the
audit threshold only with a documented reason. Do not simply delete flags or
mark a case approved to bypass the gate. Once the report has no unresolved
candidates, the training workflow can proceed.
