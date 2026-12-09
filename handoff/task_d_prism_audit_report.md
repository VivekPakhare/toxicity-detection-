# Task D: PRISM Hinglish Label Audit Report (AI-Assisted Audit)

- **Date:** 2026-12-09
- **Task ID:** `D_prism_label_audit`
- **Target Sheet:** `annotation/tasks/prism_label_audit_sample.csv` (`150` rows from `prism` `lang=hinglish`, `train`/`val`/`test`)
- **Pre-edit Backup:** `annotation/backups/prism_label_audit_sample.csv`
- **Source File Preserved Unchanged:** `results/data_analysis/prism_label_audit_sample.csv`
- **Auditor Tag:** `ai_audit_2026-12-09` (all `notes` prefixed with `[AI_AUDIT]`)
- **Tracker Status:** `AI_AUDITED_NEEDS_HUMAN` (intentionally **not** marked human-complete in `annotation/tracker.csv` via `annotation/scripts/summarize.py`)

> **Provenance Notice:** All `150` rows below were audited by an AI assistant (`annotator = "ai_audit_2026-12-09"`). None of these decisions are independent human-verified gold annotations. Preserved read-only columns (`dataset`, `split`, `id`, `text`, `label_original`, `my_label`) were kept identical to `results/data_analysis/prism_label_audit_sample.csv`.

---

## 1. Summary Counts (150 PRISM Records)

| Category | Count | Share | Definition / Notes |
| :--- | ---: | ---: | :--- |
| **Total records processed** | **150** | **100.0%** | `98` train, `13` val, `39` test (`96` `label_original=0`, `54` `label_original=1`) |
| **No detected label issue** | **69** | **46.0%** | `human_label == label_original` with no `[NEEDS_HUMAN_REVIEW]` flag (`58` non-hate `0`, `11` hate `1`) |
| **Consistent label, edge check flagged** | **2** | **1.3%** | `human_label == label_original`, flagged for boundary check (`train_11613` `0->0`; `train_13635` `1->1` isolated slur) |
| **Potential label errors (`human_label != label_original`)** | **41** | **27.3%** | `19` potential false negatives (`0 -> 1`) + `22` potential false positives (`1 -> 0`) |
| **Ambiguous / insufficient context (`human_label = uncertain`)** | **38** | **25.3%** | `18` from `label_original=0`, `20` from `label_original=1` |
| **Total flagged requiring human review (`[NEEDS_HUMAN_REVIEW]`)** | **81** | **54.0%** | `41` direct disagreements + `38` `uncertain` + `2` consistent-label boundary cases |

### Cross-Tabulation: `label_original` vs. AI Audit Suggestion (`human_label`)

| `label_original` \ `human_label` | `0` (Non-Hate) | `1` (Hate/Toxic) | `uncertain` | Total |
| :--- | ---: | ---: | ---: | ---: |
| **`0` (Non-Hate)** | 59 | **19** | 18 | **96** |
| **`1` (Hate/Toxic)** | **22** | 12 | 20 | **54** |
| **Total** | **81** | **31** | **38** | **150** |

### Split Breakdown (`split` x `label_original` x `human_label`)

| Split | `label_original` | Audit `0` | Audit `1` | Audit `uncertain` | Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `train` | `0` | 41 | 10 | 12 | 63 |
| `train` | `1` | 16 | 9 | 10 | 35 |
| `val` | `0` | 6 | 1 | 1 | 8 |
| `val` | `1` | 3 | 0 | 4 | 7 |
| `test` | `0` | 12 | 8 | 5 | 25 |
| `test` | `1` | 3 | 3 | 6 | 12 |

Confidence breakdown across the `150` rows: `high = 89`, `medium = 27`, `low = 34`.

---

## 2. Systemic Noise & Label-Definition Ambiguities Identified

Rather than inventing project rules on borderline categories, this audit flags the following systemic issues for human adjudication before using PRISM in primary comparisons:

1. **Keyword-Triggered False Positives (`label_original = 1` -> `0`, `22` rows):**
   - Benign literal occurrences of `"I hate ..."` (e.g., `train_00460` `"i hate sarrdi"` [winter], `train_16552` `"i hate laddooss"`, `train_04018` hostel annoyance, `train_05772` CA joke) were labeled `1`.
   - Counter-speech, anti-rape pleas, and political accountability critiques containing `"rape"`, `"murder"`, or `"nafrat"` (`train_00366`, `train_00160`, `train_04765`, `val_02361`, `val_01957`, `train_06265`, `train_07207`, `test_04284`, `train_17332`, `train_16226`) were labeled `1`.
2. **Missed Severe Abuse / Slurs (`label_original = 0` -> `1`, `19` rows):**
   - Tweets containing explicit severe profanity (`chuttiye`, `Bhosdi ke`, `MC`, `phuddu`, `suar`, `haram khor`), directed sexualized harassment/threats, and overt anti-group communal stereotyping (`Aey Abdul`, `Mullon`, Pakistani/Indian slurs) were mislabeled `0`.
3. **Boundary Ambiguity: Reality-TV / Celebrity Dislike Without Slurs (`9` rows marked `uncertain`):**
   - Bigg Boss / fandom tweets such as `"I hate vikash arshi"`, `"I hate pungi"`, `"I hate her"`, `"I hate lopa"` lack slurs or protected-group hate. Whether non-slur personal dislike counts as `0` (non-hate) or `1` (mild toxicity) needs an explicit human guideline ruling.
4. **Isolated Single-Word Vocabulary Artifacts (`9` rows):**
   - `8` isolated single tokens with zero sentence context were marked `uncertain` (`val_01062` `chodela`, `train_06301` `chodoonga`, `train_03518` `kaat`, `val_01874` `mammey`, `train_08776` `chhola`, `train_00149` `chodhunga`, `test_05644` `maarey`, `train_17031` `backar`) and `1` (`train_13635` `bhonsriwala`) kept `1` (`medium`) with `[NEEDS_HUMAN_REVIEW]` as an explicit standalone slur without a target. Note especially homographic/ambiguous spellings (`chodoonga` / `chodhunga` = `chhodunga` "will leave/spare" vs vulgar `chodunga`).

---

## 3. Record Lists Requiring Human Review (`81` Rows)

### 3.1 Potential False Negatives (`label_original = 0` -> Audit `1`, `19` rows)
`train_14540`, `test_06990`, `test_01825`, `train_04709`, `test_07239`, `test_01743`, `test_07458`, `train_03018`, `test_03736`, `val_02529`, `train_15004`, `train_17679`, `train_05035`, `train_01648`, `train_13302`, `test_00177`, `test_01739`, `train_12523`, `train_09114`

### 3.2 Potential False Positives (`label_original = 1` -> Audit `0`, `22` rows)
`test_04284`, `train_00366`, `train_03768`, `train_00160`, `train_04765`, `val_02361`, `val_02375`, `train_05519`, `train_06265`, `train_00460`, `train_16552`, `test_02210`, `train_04018`, `train_01811`, `val_01957`, `train_05772`, `train_04945`, `test_08653`, `train_07207`, `train_16226`, `train_10397`, `train_17332`

### 3.3 Ambiguous / Insufficient Context (`human_label = uncertain`, `38` rows)
`test_02333`, `train_02699`, `train_14544`, `train_10660`, `test_04684`, `train_15566`, `test_04790`, `val_01062`, `train_06301`, `train_10211`, `train_12167`, `val_02751`, `train_14639`, `train_07400`, `train_16881`, `train_05116`, `train_00174`, `train_03518`, `train_12949`, `val_01874`, `test_07124`, `train_08776`, `test_01802`, `test_08624`, `val_02035`, `val_01799`, `train_00149`, `test_03567`, `test_06517`, `train_17045`, `train_08579`, `test_08232`, `test_05644`, `train_11390`, `train_17031`, `train_04332`, `train_12676`, `test_05775`

### 3.4 Consistent Label with Boundary Flag (`2` rows)
- `train_11613` (`0 -> 0`, `medium`): Indo-Pak cricket banter using `pakis` self-referentially.
- `train_13635` (`1 -> 1`, `medium`): Standalone slur `bhonsriwala` lacking sentence context.

---

## 4. Files Modified and Created

- **Modified:**
  - `annotation/tasks/prism_label_audit_sample.csv` (Task D AI audit values written to `human_label`, `annotator`, `confidence`, `notes`; source columns preserved)
  - `annotation/scripts/summarize.py` (sets `status = "AI_AUDITED_NEEDS_HUMAN"` when all annotators are `ai_*` prefixes so AI-audited tasks are never marked human-complete)
  - `annotation/tracker.csv` (`D_prism_label_audit` updated to `ai_audit_2026-12-09`, `AI_AUDITED_NEEDS_HUMAN`; Tasks A–C also reflect `AI_AUDITED_NEEDS_HUMAN`)
  - `tests/test_annotation_workflow.py` (added `test_task_d_prism_audit_populated_and_tracker_distinguishes_ai_from_human`)
  - `notes/decision_log.md` (logged Task D audit & tracker status decision)
- **Created:**
  - `annotation/backups/prism_label_audit_sample.csv`
  - `handoff/task_d_prism_audit_report.md`

---

## 5. Validation & Reproduction Commands

```powershell
.\.venv\Scripts\python.exe annotation/scripts/validate.py
.\.venv\Scripts\python.exe annotation/scripts/summarize.py --update-tracker
.\.venv\Scripts\python.exe -m unittest -v tests/test_annotation_workflow.py tests/test_new_datasets.py tests/test_noise_detect.py tests/test_noise_generate.py tests/test_eval_metrics.py
```
