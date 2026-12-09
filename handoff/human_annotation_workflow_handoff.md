# Human Annotation Workflow Handoff

## 1. Repository Branch and Commit Inspected

- **Active branch:** `b1` at commit `50d4a48` (*"Add files via upload"*, tracking `Hate_speech_dataset.csv`, `Hinglish_Profanity_List.csv`, `THAR-Dataset.csv`), ahead of `846db4f` (*"Track src/data, datasets, processed/noisy data, and results"*).
- **Other local branches:** `main` (`6b6608e`), `piyush/train-pipeline` (`846db4f`).
- **Pre-existing local diff / untracked state before this task:** Zero modified tracked files (`git diff --name-status` empty); pre-existing untracked items `inspect_datasets.py`, `inspect_details.py`, `models/`, `results/eval_smoke/`, `results/models_check.csv`, `results/preds_smoke/`.
- **Source integrity after completing this task:** Zero existing tracked files, raw datasets, processed/noisy CSVs, or `configs/spelling_variants.yaml` were modified.

---

## 2. Complete Annotation Task Inventory

### Core Tasks (A–E)

| Task | Source File | Records | Double Annotation | Human Input Columns | Completion | Guideline |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **A1: Natural Noise (HASOC 2021)** | `data/noise/natural_annotation_hasoc2021.csv` | 120 | Required (`20` rows, `double_annotate=1`) | `canonical_final`, `annotator`, `notes` | `0 / 120` (0%) | `annotation/guidelines/task_a_natural_noise.md` |
| **A2: Natural Noise (HiFoX)** | `data/noise/natural_annotation_hifox.csv` | 120 | Required (`20` rows, `double_annotate=1`) | `canonical_final`, `annotator`, `notes` | `0 / 120` (0%) | `annotation/guidelines/task_a_natural_noise.md` |
| **A3: Natural Noise (Indo-HateSpeech)** | `data/noise/natural_annotation_indohatespeech.csv` | 120 | Required (`20` rows, `double_annotate=1`) | `canonical_final`, `annotator`, `notes` | `0 / 120` (0%) | `annotation/guidelines/task_a_natural_noise.md` |
| **B: Generator Validation** | `results/noise/generator_validation_sample.csv` | 180 | Optional | `readable`, `meaning_preserved`, `realistic`, `notes`, `annotator` | `0 / 180` (0%) | `annotation/guidelines/task_b_generator_validation.md` |
| **C: Detector Validation** | `results/noise/detector_check_sample.csv` | 248 | Optional | `my_verdict`, `notes`, `annotator` | `0 / 248` (0%) | `annotation/guidelines/task_c_detector_validation.md` |
| **D: PRISM Label Audit** | `results/data_analysis/prism_label_audit_sample.csv` | 150 | Optional | `human_label`, `annotator`, `confidence`, `notes` | `0 / 150` (0%) | `annotation/guidelines/task_d_prism_label_audit.md` |
| **E1: Variants v2 (HASOC 2021)** | `results/noise/variant_candidates_v2_hasoc2021.csv` | 232 | Optional | `is_same_lemma`, `canonical_form`, `include_variant`, `annotator`, `confidence`, `notes` | `0 / 232` (0%) | `annotation/guidelines/task_e_spelling_variants.md` |
| **E2: Variants v2 (HiFoX)** | `results/noise/variant_candidates_v2_hifox.csv` | 478 | Optional | `is_same_lemma`, `canonical_form`, `include_variant`, `annotator`, `confidence`, `notes` | `0 / 478` (0%) | `annotation/guidelines/task_e_spelling_variants.md` |
| **E3: Variants v2 (Indo-HateSpeech)** | `results/noise/variant_candidates_v2_indohatespeech.csv` | 527 | Optional | `is_same_lemma`, `canonical_form`, `include_variant`, `annotator`, `confidence`, `notes` | `0 / 527` (0%) | `annotation/guidelines/task_e_spelling_variants.md` |
| **E4: Variants v2 (PRISM)** | `results/noise/variant_candidates_v2_prism.csv` | 540 | Optional | `is_same_lemma`, `canonical_form`, `include_variant`, `annotator`, `confidence`, `notes` | `0 / 540` (0%) | `annotation/guidelines/task_e_spelling_variants.md` |

### Additional Annotation-Ready / Pool Files Found in Repo (Outside Tasks A–E)

- `data/processed/lexicon_mathur2018.csv` (`209` rows; columns `word, gloss, severity, variant_group_id, canonical`; `canonical` is `0 / 209` filled, noted in `notes/decision_log.md` as left for team review).
- `data/noise/natural_candidates_{hasoc2021,hifox,indohatespeech,prism}.csv` (`254`, `228`, `2,311`, `220` rows; columns `id, dataset, split, text, detectors_fired, hate, canonical_text`; full test-split candidate pools from which Task A's 120-row samples were drawn; PRISM has no `natural_annotation_prism.csv`).
- `results/noise/variant_candidates_{hasoc2021,hifox,indohatespeech,prism}.csv` (superseded v1 files replaced by `variant_candidates_v2_*.csv`).

---

## 3. Exact Record Counts

- **Task A primary sheets:** `120 + 120 + 120 = 360` rows (`20` `double_annotate=1` rows each -> `60` double-annotation rows in `annotation/double_annotation/`).
  - HASOC `hate`: `1=64`, `0=56` | HiFoX `hate`: `0=67`, `1=53` | Indo `hate`: `0=93`, `1=27`.
- **Task B (`generator_validation_sample.csv`):** `180` rows (`20` per type × `9` types from HiFoX `val`, `medium`; `40` unique `id`s reused across noise types).
- **Task C (`detector_check_sample.csv`):** `248` rows (`hifox=56`, `hasoc2021=87`, `indohatespeech=105`; `masking=45`, `missing_space=45`, `spelling_variant=45`, `script_mix=30`, `emoji_glued=30`, `elongation=27`, `leet=26`; `246` unique `id`s because `2` rows fired two detectors).
- **Task D (`prism_label_audit_sample.csv`):** `150` rows (`train=98`, `test=37`, `val=15`; `label_original`: `0=96`, `1=54`; `my_label`: `0 / 150` filled).
- **Task E (`variant_candidates_v2_*.csv`):** `232 + 478 + 527 + 540 = 1,777` rows (each includes `125` lexicon rows across `35` groups + corpus groups).
- **Total Core Annotation Workload:** **`2,715` primary rows + `60` double-annotation rows = `2,775` human row judgments**.

---

## 4. Files Created and Modified

- **Modified existing files:** None (`0`).
- **Created files (25 total):**
  - `annotation/README.md`
  - `annotation/tracker.csv`
  - `annotation/guidelines/task_a_natural_noise.md`
  - `annotation/guidelines/task_b_generator_validation.md`
  - `annotation/guidelines/task_c_detector_validation.md`
  - `annotation/guidelines/task_d_prism_label_audit.md`
  - `annotation/guidelines/task_e_spelling_variants.md`
  - `annotation/scripts/prepare_sheets.py`
  - `annotation/scripts/validate.py`
  - `annotation/scripts/summarize.py`
  - `annotation/tasks/natural_annotation_hasoc2021.csv`
  - `annotation/tasks/natural_annotation_hifox.csv`
  - `annotation/tasks/natural_annotation_indohatespeech.csv`
  - `annotation/tasks/generator_validation_sample.csv`
  - `annotation/tasks/detector_check_sample.csv`
  - `annotation/tasks/prism_label_audit_sample.csv`
  - `annotation/tasks/variant_candidates_v2_hasoc2021.csv`
  - `annotation/tasks/variant_candidates_v2_hifox.csv`
  - `annotation/tasks/variant_candidates_v2_indohatespeech.csv`
  - `annotation/tasks/variant_candidates_v2_prism.csv`
  - `annotation/double_annotation/natural_annotation_hasoc2021_annotator2.csv`
  - `annotation/double_annotation/natural_annotation_hifox_annotator2.csv`
  - `annotation/double_annotation/natural_annotation_indohatespeech_annotator2.csv`
  - `tests/test_annotation_workflow.py`
  - `handoff/human_annotation_workflow_handoff.md` (this file)

---

## 5. Annotation Schemas and Allowed Values

| Task Group | Preserved Read-Only Columns | Human Columns & Allowed Values | Composite Unique Key |
| :--- | :--- | :--- | :--- |
| **A (Natural Noise)** | `id`, `dataset`, `text`, `detectors_fired`, `hate`, `canonical_suggested`, `double_annotate` | `canonical_final` (free text), `annotator` (reviewer ID), `notes` (free text) | `id` |
| **B (Generator Validation)** | `id`, `noise_type`, `text_orig`, `text_noisy` | `readable` (`yes`/`no`/`uncertain`), `meaning_preserved` (`yes`/`no`/`uncertain`), `realistic` (`yes`/`no`/`uncertain`), `notes` (free text), `annotator` (reviewer ID) | `(id, noise_type)` |
| **C (Detector Validation)** | `dataset`, `id`, `detector`, `matched_span`, `text` | `my_verdict` (`correct`/`incorrect`/`uncertain`), `notes` (free text), `annotator` (reviewer ID) | `(dataset, id, detector)` |
| **D (PRISM Label Audit)** | `dataset`, `split`, `id`, `text`, `label_original`, `my_label` | `human_label` (`0`/`1`/`uncertain`), `annotator` (reviewer ID), `confidence` (`high`/`medium`/`low`), `notes` (free text) | `id` |
| **E (Spelling Variants)** | `group_id`, `form`, `freq`, `share_in_group`, `edit_dist`, `source` | `is_same_lemma` (`yes`/`no`/`uncertain`), `canonical_form` (free text; required if `include_variant=yes`), `include_variant` (`yes`/`no`/`uncertain`), `annotator` (reviewer ID), `confidence` (`high`/`medium`/`low`), `notes` (free text) | `(group_id, form)` |

---

## 6. Double-Annotation Plan and Validation

- **Assignment verification:** Matches `notes/decision_log.md` entry #21 (`120` rows per dataset, `20` rows flagged `double_annotate == 1`, `100` rows `0`).
- **Independent workflow:** Annotator 1 fills all `120` rows in `annotation/tasks/natural_annotation_{ds}.csv`. Annotator 2 fills only the `20` `double_annotate == 1` rows in `annotation/double_annotation/natural_annotation_{ds}_annotator2.csv` without viewing Annotator 1's `canonical_final` or `notes`.
- **Automated checks:**
  - `annotation/scripts/validate.py` verifies `double_annotate == 1` count (`20`), exact ID alignment with `_annotator2.csv`, and exact source-column equality (`text`, `detectors_fired`, `hate`, `canonical_suggested`).
  - `annotation/scripts/summarize.py` computes `exact_agree`, `exact_agree_pct`, `normalized_agree`, and `normalized_agree_pct` over the `20` paired rows once both annotators complete them.

---

## 7. AI-Assisted Features

- **None generated.** Zero AI-generated labels, predictions, or text rewrites were injected into any annotation sheet.
- Task A's `canonical_suggested` column comes strictly from the repository's pre-existing deterministic rule function (`_canonical_suggestion` in `src/noise/generate.py`) and is kept read-only and separate from `canonical_final`.
- No dataset text was sent to any external service or API.

---

## 8. Commands to Start and Validate the Workflow

```powershell
# 1. Inspect current completion tracker & double-annotation summary
.\.venv\Scripts\python.exe annotation/scripts/summarize.py

# 2. Validate schema, allowed values, source preservation, and double-annotation integrity
.\.venv\Scripts\python.exe annotation/scripts/validate.py

# 3. Refresh annotation/tracker.csv after editing sheets
.\.venv\Scripts\python.exe annotation/scripts/summarize.py --update-tracker

# 4. Strict completion check (once all rows are annotated)
.\.venv\Scripts\python.exe annotation/scripts/validate.py --strict-complete

# 5. Run workflow + repository unit tests
.\.venv\Scripts\python.exe -m unittest -v tests/test_annotation_workflow.py tests/test_noise_detect.py tests/test_noise_generate.py tests/test_eval_metrics.py
```

---

## 9. Test Results

- `.\.venv\Scripts\python.exe annotation/scripts/prepare_sheets.py` -> `Prepared 10 annotation sheets (2715 primary rows) under annotation/.`
- `.\.venv\Scripts\python.exe annotation/scripts/validate.py` -> `VALIDATION PASSED (schema-and-integrity): all 10 annotation tasks verified.`
- `.\.venv\Scripts\python.exe annotation/scripts/summarize.py --update-tracker` -> `Total primary rows: 2715 | Annotated: 0`; double-annotation rows `[20, 20, 20]`.
- `.\.venv\Scripts\python.exe -m unittest -v tests/test_annotation_workflow.py tests/test_noise_detect.py tests/test_noise_generate.py tests/test_eval_metrics.py`:
  - **`28 / 28` tests passed** in `3.697s` (`3` in `test_annotation_workflow.py`, `14` in `test_noise_detect.py`, `6` in `test_noise_generate.py`, `5` in `test_eval_metrics.py`).
  - Temporary-copy tests verified detection of duplicate IDs, invalid enum values, missing required columns, modified source fields (`hate`), flipped `double_annotate` flags, Unicode/Devanagari/emoji round-trip preservation, `--strict-complete` failure on blank sheets and pass on populated sheets, and double-annotation agreement calculation (`19/20` exact match).

---

## 10. Errors Encountered

1. **`argparse` `%`-formatting crash in `annotation/scripts/validate.py`** when running initial validation:
   ```text
   Traceback (most recent call last):
     File "C:\Users\Piyush Ghadge\AppData\Local\Programs\Python\Python314\Lib\argparse.py", line 1747, in _check_help
       formatter._expand_help(action)
     File "C:\Users\Piyush Ghadge\AppData\Local\Programs\Python\Python314\Lib\argparse.py", line 678, in _expand_help
       return help_string % params
   TypeError: %o format: an integer is required, not dict
   ...
   ValueError: badly formed help string
   ```
2. **Row-sum typo in `annotation/README.md`:** Initial draft stated `2,705` primary rows instead of the actual sum `2,715` (`360 + 180 + 248 + 150 + 1,777`).

---

## 11. Fixes Applied

1. Escaped `100%` -> `100%%` in `annotation/scripts/validate.py` (`--strict-complete` `help` string) and confirmed `validate.py` exits `0`.
2. Corrected `2,705` -> `2,715` in `annotation/README.md`.

---

## 12. Unresolved Issues and Blockers

- **Excel workbook (`.xlsx`) not generated:** Neither `openpyxl` nor `xlsxwriter` is installed in `.venv`; all sheets are UTF-8 CSVs as required (`annotation/README.md` instructs UTF-8 import in Excel/LibreOffice/VS Code).
- **Human annotations pending:** All `2,715` primary rows and `60` double-annotation rows are currently `NOT_STARTED` (`0.0%`), awaiting human review.
- **Additional un-triaged files:** `data/processed/lexicon_mathur2018.csv` (`209` rows with blank `canonical`) and `data/noise/natural_candidates_prism.csv` (`220` rows) remain outside Tasks A–E if the team later wants them reviewed.

---

## 13. Recommended First Task

Start with **Task D (`annotation/tasks/prism_label_audit_sample.csv`, 150 rows)** and **Task C (`annotation/tasks/detector_check_sample.csv`, 248 rows)**:
- Both use fast discrete labels (`0`/`1`/`uncertain` and `correct`/`incorrect`/`uncertain`), take the least time per row, and resolve upstream project risks first: Task D determines whether PRISM Hinglish labels (`docs/DATASETS.md` flagged as unverified) are reliable enough for evaluation, and Task C measures detector precision before calibrating noise rates or downstream evaluation.
- Recommended order: **Task D -> Task C -> Task B -> Task E -> Task A**.

---

## 14. Exact Instructions for Human Annotators to Begin

1. Read [annotation/README.md](annotation/README.md) and the guideline for your chosen task under `annotation/guidelines/`.
2. Open the target CSV in `annotation/tasks/` with **UTF-8 encoding** (e.g., VS Code Edit CSV, LibreOffice Calc UTF-8, or Excel *Data -> From Text/CSV -> 65001: Unicode (UTF-8)*).
3. For **Task D** first: hide `label_original` and `my_label` while reading `text`; fill `human_label` (`0`, `1`, or `uncertain`), `confidence` (`high`, `medium`, `low`), `annotator`, and `notes`.
4. Never edit read-only source columns (`id`, `text`, `hate`, `label_original`, `my_label`, `double_annotate`, etc.).
5. For **Task A**, Annotator 1 fills `annotation/tasks/natural_annotation_{ds}.csv` and Annotator 2 independently fills `annotation/double_annotation/natural_annotation_{ds}_annotator2.csv`.
6. After saving, run:
   ```powershell
   .\.venv\Scripts\python.exe annotation/scripts/validate.py
   .\.venv\Scripts\python.exe annotation/scripts/summarize.py --update-tracker
   ```
