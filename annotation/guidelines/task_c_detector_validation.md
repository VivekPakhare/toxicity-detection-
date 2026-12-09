# Task C Guideline: Noise Detector Validation

## File
- `annotation/tasks/detector_check_sample.csv` (`248` rows sampled across `hifox`, `hasoc2021`, `indohatespeech` and `7` detectors; unique key `(dataset, id, detector)`).

## Columns
- **Read-only (do NOT modify):** `dataset`, `id`, `detector`, `matched_span`, `text`
- **Human input:**
  - `my_verdict`: `correct`, `incorrect`, or `uncertain`
  - `notes`: Free text (especially for `incorrect` or `uncertain` cases, e.g., false positive cause).
  - `annotator`: Your reviewer identifier.

## Rules
1. Judge whether **both** the claimed `detector` noise category and the reported `matched_span` are genuinely supported by `text`.
2. **Do not infer correctness merely because a detector fired.** Watch closely for known false-positive patterns:
   - `leet`: alphanumeric tokens/handles/times (`24x7`), missing spaces around punctuation, or non-leet symbols.
   - `masking`: formatting asterisks (`*emphasis*`) or split words rather than censored profanity.
   - `missing_space`: URLs/domains/abbreviations or intentional compound tokens.
   - `spelling_variant`: valid distinct words/inflections misflagged as non-canonical variants.
3. Use **exact lowercase** verdicts: `correct`, `incorrect`, or `uncertain`.
