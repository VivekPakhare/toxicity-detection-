# Task B Guideline: Synthetic Noise Generator Validation

## File
- `annotation/tasks/generator_validation_sample.csv` (`180` rows: `20` per noise type × `9` types from HiFoX `val`, `medium` level; unique key `(id, noise_type)`).

## Columns
- **Read-only (do NOT modify):** `id`, `noise_type`, `text_orig`, `text_noisy`
- **Human input:**
  - `readable`: `yes`, `no`, or `uncertain` — Is `text_noisy` still readable by a Hinglish speaker?
  - `meaning_preserved`: `yes`, `no`, or `uncertain` — Does `text_noisy` preserve the original intent and toxicity/non-toxicity of `text_orig`?
  - `realistic`: `yes`, `no`, or `uncertain` — Does the perturbation look realistic for Hinglish social media noise of type `noise_type`?
  - `notes`: Free text explaining any readability failure, semantic shift, or unnatural artifact.
  - `annotator`: Your reviewer identifier.

## Rules
1. Always compare `text_orig` and `text_noisy` side-by-side in context of `noise_type`.
2. Use **exact lowercase** values `yes`, `no`, or `uncertain` for the three boolean fields.
3. Do not assume a sample is valid just because it was generated cleanly; mark `no` or `uncertain` whenever meaning changes or the output is unreadable.
