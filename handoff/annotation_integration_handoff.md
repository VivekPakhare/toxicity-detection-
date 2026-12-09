# Human Annotation Workflow Selective Integration Handoff

## 1. Branches
- **Source Branch**: `origin/b1`
- **Destination Branch**: Local `main` (at `eca725f7fd078a394f4275c65706af0c4f411d32`)
- **Integration Method**: Selective restoration (`git -c core.autocrlf=false restore --source origin/b1 -- annotation/ tests/test_annotation_workflow.py handoff/human_annotation_workflow_handoff.md`) — no branch merge, pull, reset, commit, or push was performed.

## 2. Source Commit SHA
- `db72bb307ceba255e78d050e010d88efc3854b84` (`origin/b1`)

## 3. Transferred Files
All 25 files from `origin/b1` belong strictly to the human annotation workflow:

### `annotation/` (23 files)
1. `annotation/README.md`
2. `annotation/tracker.csv`
3. `annotation/double_annotation/natural_annotation_hasoc2021_annotator2.csv`
4. `annotation/double_annotation/natural_annotation_hifox_annotator2.csv`
5. `annotation/double_annotation/natural_annotation_indohatespeech_annotator2.csv`
6. `annotation/guidelines/task_a_natural_noise.md`
7. `annotation/guidelines/task_b_generator_validation.md`
8. `annotation/guidelines/task_c_detector_validation.md`
9. `annotation/guidelines/task_d_prism_label_audit.md`
10. `annotation/guidelines/task_e_spelling_variants.md`
11. `annotation/scripts/prepare_sheets.py`
12. `annotation/scripts/summarize.py`
13. `annotation/scripts/validate.py`
14. `annotation/tasks/detector_check_sample.csv`
15. `annotation/tasks/generator_validation_sample.csv`
16. `annotation/tasks/natural_annotation_hasoc2021.csv`
17. `annotation/tasks/natural_annotation_hifox.csv`
18. `annotation/tasks/natural_annotation_indohatespeech.csv`
19. `annotation/tasks/prism_label_audit_sample.csv`
20. `annotation/tasks/variant_candidates_v2_hasoc2021.csv`
21. `annotation/tasks/variant_candidates_v2_hifox.csv`
22. `annotation/tasks/variant_candidates_v2_indohatespeech.csv`
23. `annotation/tasks/variant_candidates_v2_prism.csv`

### Tests & Documentation (2 files)
24. `tests/test_annotation_workflow.py`
25. `handoff/human_annotation_workflow_handoff.md`

*(Note: running the Python scripts also generated untracked bytecode files in `annotation/scripts/__pycache__/`, which are ignored by `.gitignore`.)*

## 4. Total File Count
- **25 files** transferred from `origin/b1`.

## 5. Compatibility Check & Conflict Resolution
- **Source & Schema Compatibility**:
  - `annotation/scripts/prepare_sheets.py`, `annotation/scripts/validate.py`, and `annotation/scripts/summarize.py` resolve all 10 tasks (`A1_natural_hasoc2021` through `E4_variants_prism`) using UTF-8 reads against existing CSVs in `data/noise/`, `results/noise/`, and `results/data_analysis/` on `main`.
  - `configs/paths.yaml` (which defines raw dataset roots under `datasets/`) has no conflict and requires no changes.
  - Byte/DataFrame comparison confirmed that all 10 task CSVs (and all 3 double-annotation CSVs) on `origin/b1` match the corresponding source files on `main` 100% (`text`, `canonical_suggested`, IDs, and metadata).
- **Windows CRLF Conflict Identified & Resolved**:
  - Initial restoration with default Windows Git settings (`core.autocrlf=true`) converted `\n` bytes inside quoted multiline text cells in `annotation/tasks/natural_annotation_hasoc2021.csv` (28 rows), `annotation/tasks/natural_annotation_indohatespeech.csv` (3 rows), and their `_annotator2.csv` double-annotation sheets into `\r\n`.
  - That caused `tests.test_annotation_workflow.TestAnnotationWorkflow.test_real_annotation_sheets_pass_schema_validation` and `python annotation/scripts/validate.py` to fail with 4 `preserved_cols` errors (`[A1_natural_hasoc2021]` and `[A3_natural_indohatespeech]` `text` and `canonical_suggested`).
  - No existing `main` files were modified to bypass this. Instead, the 25 annotation files from `origin/b1` were re-restored cleanly with `git -c core.autocrlf=false restore --source origin/b1 -- annotation/ tests/test_annotation_workflow.py handoff/human_annotation_workflow_handoff.md`, preserving exact `origin/b1` line endings and embedded cell newlines.

## 6. Checks & Exact Test Results
Executed on local `main` after restoring with `core.autocrlf=false`:

- `python -m unittest -v tests.test_annotation_workflow` -> **3 tests run, 3 OK** (`1.730s`)
- `.\.venv\Scripts\python.exe -m unittest -v tests.test_annotation_workflow` -> **3 tests run, 3 OK** (`1.686s`)
- `python -m unittest -v tests.test_noise_detect tests.test_noise_generate tests.test_eval_metrics` -> **25 tests run, 25 OK** (`0.062s`)
- `python annotation/scripts/validate.py` -> **Passed**: `VALIDATION PASSED (schema-and-integrity): all 10 annotation tasks verified.`
- `python annotation/scripts/summarize.py` -> **Passed**:
  - `Total primary rows: 2715 | Annotated: 0` across all 10 tasks (`A1`: 120, `A2`: 120, `A3`: 120, `B`: 180, `C`: 248, `D`: 150, `E1`: 232, `E2`: 478, `E3`: 527, `E4`: 540).
  - Double annotation (Task A): 20 rows each for `A1_natural_hasoc2021`, `A2_natural_hifox`, `A3_natural_indohatespeech` (`both_annotated = 0`).

## 7. Scope & Safety Confirmation
- `git status --short` shows only untracked workflow additions (`annotation/`, `tests/test_annotation_workflow.py`, `handoff/human_annotation_workflow_handoff.md`, and `handoff/annotation_integration_handoff.md`).
- `git diff --stat` is empty — zero tracked files on `main` were modified or deleted.
- Existing `datasets/`, `data/`, `src/`, `results/`, training/noise/evaluation pipelines, and frontend work on `main` remain untouched.
- Note on pre-existing work prior to checkout: uncommitted work from branch `integrate-human-annotation` was safely preserved in `stash@{0}` (`safety-stash-before-annotation-integration`, including untracked files) before switching to `main`.

## 8. Remaining Items & Operational Notes
- **Not Committed or Pushed**: All integrated files remain uncommitted in local `main` pending user review.
- **CSV Line-Ending Caution on Windows**: Because Git `core.autocrlf` is `true` in this environment, committing and later checking out `annotation/tasks/*.csv` on Windows without CSV text protection (such as `.gitattributes` marking `*.csv -text`, `core.autocrlf=false`, or re-running `annotation/scripts/prepare_sheets.py --force`) can re-corrupt embedded `\n` characters inside quoted multiline cells.
- **Annotation Status**: Human annotation has not started (`0 / 2,715` primary rows and `0 / 60` double-annotation rows filled).
- **Excluded `origin/b1` Changes**: 96 unrelated files present in `origin/b1` (including `srivastava`/`thar` datasets, generated noisy CSVs, and new-dataset analysis reports) were intentionally excluded from `main`.
