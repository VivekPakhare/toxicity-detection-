# Task D Guideline: PRISM Hinglish Label Audit

## File
- `annotation/tasks/prism_label_audit_sample.csv` (`150` rows sampled from PRISM `lang=hinglish` across `train`, `val`, `test`).

## Columns
- **Read-only (do NOT modify):** `dataset`, `split`, `id`, `text`, `label_original`, `my_label`
- **Human input:**
  - `human_label`: `0` (non-hate / non-toxic), `1` (hate / toxic), or `uncertain`
  - `confidence`: `high`, `medium`, or `low`
  - `annotator`: Your reviewer identifier.
  - `notes`: Free text explaining ambiguity, sarcasm, counter-speech, or apparent mislabeling in `label_original`.

## Blind Review Protocol
1. **Judge `text` independently BEFORE looking at `label_original` or `my_label`** (hide those columns in your spreadsheet viewer while annotating).
2. Enter `human_label` (`0`, `1`, or `uncertain`), `confidence` (`high`, `medium`, or `low`), `annotator`, and optional `notes`.
3. **Never treat `label_original` or `my_label` as verified ground truth**, and never modify either column.
