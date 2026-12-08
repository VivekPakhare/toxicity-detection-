# Human Annotation Workflow (`annotation/`)

This directory contains isolated, annotation-ready copies of all five project human-annotation tasks (`2,715` primary rows + `60` double-annotation rows), task guidelines, a master tracker, and validation/summary scripts.

**Source files in `data/` and `results/` are never modified directly.** All edits happen inside `annotation/tasks/` and `annotation/double_annotation/`.

## Directory Layout

- `annotation/tasks/` — 10 primary UTF-8 CSV sheets (Tasks A–E).
- `annotation/double_annotation/` — 3 independent 20-row sheets for Annotator 2 on Task A (`double_annotate == 1`).
- `annotation/guidelines/` — Task-specific instructions and allowed values (`task_a_*` through `task_e_*`).
- `annotation/tracker.csv` — Master progress tracker (source, row count, annotator, status, completion %).
- `annotation/scripts/prepare_sheets.py` — Generates/refreshes `annotation/tasks/`, `annotation/double_annotation/`, and `tracker.csv` from source CSVs without modifying sources.
- `annotation/scripts/validate.py` — Validates schemas, allowed values, duplicate composite keys, source-field preservation, `double_annotate` consistency, and (with `--strict-complete`) 100% completion.
- `annotation/scripts/summarize.py` — Reports per-task completion, annotators, and Task A double-annotation agreement; optionally refreshes `annotation/tracker.csv`.

## Recommended Annotation Order

1. **Task D (`prism_label_audit_sample.csv`, 150 rows)** or **Task C (`detector_check_sample.csv`, 248 rows)** — Fast discrete-choice checks that validate PRISM Hinglish label quality and detector precision before downstream analysis.
2. **Task B (`generator_validation_sample.csv`, 180 rows)** — Validates synthetic noise readability, meaning preservation, and realism across the 9 noise types.
3. **Task E (`variant_candidates_v2_*.csv`, 1,777 rows across 4 datasets)** — Curates spelling-variant groups before updating `configs/spelling_variants.yaml` or building rule normalizers.
4. **Task A (`natural_annotation_*.csv`, 360 primary + 60 double-annotated rows)** — Free-text canonicalization of real noisy tweets/comments (requires the highest careful effort per row).

## How to Annotate and Return Sheets

1. Open any CSV in `annotation/tasks/` using a **UTF-8 safe editor** (Excel: *Data -> From Text/CSV -> UTF-8 (65001)*, LibreOffice Calc with UTF-8, Google Sheets, or VS Code Edit CSV). Never save with ANSI/Latin-1 encoding, which corrupts Devanagari and emojis.
2. Read the corresponding guideline in `annotation/guidelines/`.
3. Fill **only** the designated human-annotation columns and your `annotator` ID (keep lowercase controlled labels exact). **Never edit** read-only source columns (`id`, `text`, `hate`, `label_original`, `my_label`, `double_annotate`, etc.).
4. For Task A `double_annotate == 1` rows (`20` per dataset), Annotator 2 must fill `annotation/double_annotation/natural_annotation_{ds}_annotator2.csv` independently without viewing Annotator 1's `canonical_final`.
5. Validate and summarize after saving:

```powershell
.\.venv\Scripts\python.exe annotation/scripts/validate.py
.\.venv\Scripts\python.exe annotation/scripts/summarize.py --update-tracker
```

When all rows are finished, run strict completeness validation:

```powershell
.\.venv\Scripts\python.exe annotation/scripts/validate.py --strict-complete
```

## Data Protection Reminder

- Keep all `annotation/tasks/*.csv` and `annotation/double_annotation/*.csv` local unless authorized by the team and dataset licences (`docs/DATASETS.md` — HiFoX requires prior written permission before publishing).
- Never send dataset text to external APIs or services.
