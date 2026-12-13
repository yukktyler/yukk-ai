# YUKK AI dataset collection guide

## Purpose

This workflow collects candidate Khmer and English instruction/response examples into a separate pending file. It does not generate facts, certify permissions, approve records, modify the approved training manifest, or change the frozen benchmark.

## Required intake fields

Each JSONL line must be one JSON object with:

- \`id\`: stable unique identifier.
- \`language\`: exactly \`khmer\` or \`english\`.
- \`instruction\` and \`response\`: one clear request and one self-contained target answer.
- \`source\`: precise provenance (for project-authored examples, identify the authoring batch; for external material, identify the exact source).
- \`license\`: applicable license or explicit original-content basis.
- \`permission_confirmed\`: true only when the submitter has actually verified permission for the intended use.
- \`category\`: one canonical ID from the schema.
- \`review_status\`: always \`pending\` at intake.

Do not include \`reviewer\` or \`reviewed_at\` on an intake record. Do not put private conversations, secrets, personal data, scraped copyrighted text, or benchmark material into the collection.

## Prepare an incoming batch

Create a JSONL file with one object per line. Use \`schemas/instruction-draft.schema.json\` as the machine-readable shape. Never copy the illustrative values in this guide as evidence of provenance or permission.

## Validate and append

\`\`\`bash
python scripts/collect_instruction_drafts.py \\
  --input incoming/instructions_batch_001.jsonl \\
  --output data/instructions_drafts.jsonl
\`\`\`

The command validates the entire combined pending file before atomically replacing the output. It rejects invalid metadata, duplicate IDs/content, and exact prompt collisions with the frozen benchmark. A rejected batch leaves the existing draft file unchanged.

Then run:

\`\`\`bash
python scripts/audit_instruction_drafts.py --drafts data/instructions_drafts.jsonl
\`\`\`

## Human review and training boundary

A fluent Khmer reviewer should check Khmer naturalness, meaning, spelling, register, and Unicode. English examples need equivalent language review. Reviewers should independently solve or verify the answer, check safety and ambiguity, and inspect provenance and permission. Only real reviewers may create review evidence.

The pending file is intentionally not read by training preparation. Selected records may enter \`data/instructions.jsonl\` only through the separate human Review Desk/export process after independent review. Never mark a record approved just to pass an automated gate.
