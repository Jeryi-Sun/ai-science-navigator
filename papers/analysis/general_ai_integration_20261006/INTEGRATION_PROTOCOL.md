# Evidence integration for progress assessments

The integration covers the 1,077 questions for which the original AI progress rating exceeded the independent rating for progress across all scientific methods. Reviewers examined the question, both assessments, the supporting publications and their evidence excerpts. A result on an essential subproblem can establish progress on the question even when its broader goal remains open.

## Review procedure

1. Retrieve both original assessments by question identifier. Use only publications and evidence already retained in those assessments.
2. Check whether the recorded AI grade agrees with its evidence and judgment. Record the basis for each correction. A reported initial attempt can qualify for Level 2 while its effect remains unverified. Preserve source-reliability flags, including attribution concerns.
3. For resolved cases, set the integrated general rating to the larger of the independent general rating and the reviewed AI rating. Record unresolved conflicts with a null integrated rating. The maximum implements an explicit consistency rule.
4. Write a short English assessment of what the cited work achieved and what remains. Retain the DOI or URL of each source used. Distinguish direct experiments, reviews, internal cross-validation and independent replication.
5. Match the review to its input packet by identifier and line number. Validate the complete set for coverage, supporting references, rating constraints and unresolved conflicts.

The three review partitions covered records 1–360, 361–720 and 721–1,077. The files under `inputs/` contain the review packets. The validation script reads batch files from `native_outputs/`. The public protocol identifies the record-review model as R03. Token usage was unavailable.

## Output schema

Each JSONL record contains the following fields.

- `integration_index`, `item_id`.
- `original_general_level`, `ai_level`: the original values, unchanged.
- `reconciled_ai_level`: retained AI level, or the evidence-supported corrected value.
- `ai_correction_reasoning`: concrete explanation if AI changes; otherwise `""`.
- `resolved_conflict_notes`: list documenting identified and resolved contradictions;
  empty for ordinary records.
- `integrated_general_level`: the integrated maximum, or `null` for an unresolved case.
- `status`: `integrated` or `evidence_conflict`.
- `reasoning`: source-grounded scientific explanation, at least 120 characters.
- `supporting_paper_refs`: nonempty list of existing DOI/URL strings.
- `solved_components`, `remaining_named_scope`: lists of nonempty strings.
- `scope_coverage`: `none`, `narrow_ingredient`, `core_subproblem`, or `full_named_scope`.
- `dominant_solution_method`: `none`, `experimental`, `theoretical`, `computational`,
  `engineering`, `AI`, or `hybrid`.
- `independent_validation`: boolean supported by actual retained evidence.
- `evidence_conflict_notes`: empty for accepted records; concrete unresolved issues otherwise.
- `source_reliability_flags`: optional nonempty list preserving source risks even
  when the level decision is resolved. These flags also enter the consumer record.
- `source_input`: `{"file":"inputs/batch_XXXX_YYYY.jsonl","line":N}`, with the
  one-based line in the full input batch, not the integration index.
- `model_config`: `{"model":"R03","reasoning_effort":"medium",
  "execution_source":"independent record review","token_usage":null}`.
