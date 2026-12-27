# YUKK AI dataset review workflow

## Why review is required

Automated checks can catch malformed JSONL, duplicate IDs/prompts, missing fields,
unsupported languages, and missing permission declarations. They cannot determine
whether an answer is true, whether Khmer phrasing is natural, whether a translation
is faithful, or whether a source really grants model-training permission.

## Review before training

For every instruction example, a human reviewer should:

1. Confirm the source and exact permission/license basis for model training.
2. Solve or independently verify the answer; do not rely only on the supplied response.
3. Check that the Khmer or English is natural, clear, and appropriate for the task.
4. Check that the response answers the instruction without unsupported claims.
5. Check for personal data, secrets, copyrighted passages, and unsafe content.
6. Record the reviewer, date, and notes in the project's review log.
7. Mark review_status as approved only after all checks pass.

A review-status field is a declaration, not cryptographic proof that review occurred.
The project owner remains responsible for the review.

## Review benchmark cases separately

Benchmark prompts and expected answers should be held out from training. A reviewer
should independently solve each case, verify the expected answer, check language
quality, and record the result. Avoid copying the expected answer from the model's
training response. Prefer multiple independently authored cases for each capability.

## Suggested JSONL fields

Instruction records retain the required fields:
- id, language, instruction, response
- source, license, permission_confirmed

After actual human review, add:
- review_status: approved or pending
- reviewer: human reviewer identifier/name
- reviewed_at: full ISO-8601 timestamp with an explicit timezone
- optional review_notes

Benchmark records retain:
- id, language, prompt, expected, category

After independent verification, add the same review fields. Readiness requires
review_status=approved, a non-empty reviewer field, and a full ISO-8601
reviewed_at timestamp that includes a timezone (for example,
2026-12-13T03:39:54.401Z). Date-only and timezone-naive values do not pass.
These fields remain declarations: the audit cannot authenticate reviewer identity
or prove that the review was genuinely performed.

## Run the audit

Run: python scripts/audit_dataset.py

The report is written to reports/data_quality.json. The command exits successfully
when the data is structurally valid, even when it reports that the data is not ready.
This separates a useful audit report from a false claim of training readiness.

Default minimum targets are 20 instruction examples per language, 10 benchmark
cases per language, and 4 benchmark categories. These are initial project gates,
not scientifically validated sample-size guarantees. Passing them does not prove
model capability.


## Review-status structure validation

The dataset audit accepts only the string values `approved`, `pending`,
`rejected`, and `unspecified` for an optional `review_status` field in both
instruction and benchmark JSONL. A missing field is treated as `unspecified`.
Null, numbers, booleans, arrays, objects, and unknown strings fail the structural
audit with the dataset name and source line number. This prevents malformed values
from being silently counted as ordinary pending review. Valid `pending` and
`unspecified` records remain not-ready; validation never approves records or
changes their review metadata.


## Instruction review-status regression coverage

The audit regression suite also exercises instruction JSONL independently from
benchmark JSONL. It rejects null, empty, numeric, boolean, array, object, and
unknown-string instruction review statuses with the instruction dataset name and
source line number. It accepts each documented status string without changing the
record. Missing review status remains equivalent to `unspecified`; none of these
structural tests authenticates a reviewer or grants approval.


## Review-status count regression fixture

The instruction review-status tests keep the other fixture rows explicitly approved
with reviewer metadata. This isolates the single row under test: an approved status
contributes zero pending reviews, while pending, rejected, or unspecified contributes
exactly one. The fixture avoids counting unrelated default-unspecified rows as part of
the status assertion.
