# Task A Guideline: Natural-Noise Canonicalization

## Files
- Primary sheets (`120` rows each, `20` marked `double_annotate=1`):
  - `annotation/tasks/natural_annotation_hasoc2021.csv`
  - `annotation/tasks/natural_annotation_hifox.csv`
  - `annotation/tasks/natural_annotation_indohatespeech.csv`
- Independent second-annotator sheets (`20` `double_annotate=1` rows each):
  - `annotation/double_annotation/natural_annotation_hasoc2021_annotator2.csv`
  - `annotation/double_annotation/natural_annotation_hifox_annotator2.csv`
  - `annotation/double_annotation/natural_annotation_indohatespeech_annotator2.csv`

## Columns
- **Read-only (do NOT modify):** `id`, `dataset`, `text`, `detectors_fired`, `hate`, `canonical_suggested`, `double_annotate`
- **Human input:**
  - `canonical_final`: Clean canonicalized text (preserving original meaning, Hindi/English code-mix, and intended content; fix noisy spelling variants, elongation, leet substitutions, masked profanity if unambiguous, glued emojis/missing spaces, and Devanagari script-mix if part of the canonicalization target).
  - `annotator`: Your reviewer identifier (e.g., `piyush`, `vivek`).
  - `notes`: Optional free-text notes (explain uncertainty, ambiguous masked tokens, or untranslatable slang).

## Rules
1. Read `text` carefully and inspect `detectors_fired` and `canonical_suggested` (a rule-based baseline suggestion, not gold truth).
2. Enter your corrected text in `canonical_final` (even if `canonical_suggested` is already good, copy/verify it into `canonical_final` so the row counts as human-verified).
3. **Never change `hate`**, `text`, `detectors_fired`, `canonical_suggested`, or `double_annotate`.
4. **Double annotation:** Annotator 1 completes all `120` rows in `annotation/tasks/natural_annotation_{ds}.csv`. Annotator 2 completes the `20` rows in `annotation/double_annotation/natural_annotation_{ds}_annotator2.csv` **independently** without viewing Annotator 1's `canonical_final`.
