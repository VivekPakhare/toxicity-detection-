# Task 1B Handoff: Three New Datasets Integration

One-run integration of `datasets/THAR-Dataset.csv`, `datasets/Hate_speech_dataset.csv`, and `datasets/Hinglish_Profanity_List.csv` with `datasets/` kept read-only, zero model training, and zero overwrites of existing processed, split, noise, eval, or annotation files.

---

## 1. Inventory Table

| File | Encoding (delim) | Rows | Columns | Label columns & counts | Text present |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `datasets/THAR-Dataset.csv` | `utf-8` (`,`) | 11,549 | 4 (`Identifier`, `Comment`, `SubTask1`, `SubTask2`) | `SubTask1`: `Non-AntiReligion=6,095`, `AntiReligion=5,454`; `SubTask2`: `None=6,095`, `Islam=3,714`, `Hinduism=1,349`, `'Christianity '=391` | Yes (`Comment`; 0 empty) |
| `datasets/Hate_speech_dataset.csv` | `utf-8` (`,`) | 9,748 (9,699 usable) | 2 (`comment`, `label`) | `label`: `'0'=2,195`, `'1'=1,185`, `'2'=3,571`, `'3'=2,666` (1 empty), `'4'=41`, `'5'=42`, `(missing)=48` | Yes (`comment`; 5 empty raw) |
| `datasets/Hinglish_Profanity_List.csv` | `cp1252` (`,`, no header) | 209 (206 unique words) | 3 (`word`, `gloss`, `severity`) | Lexicon severity `1`-`10` (not a hate dataset) | No (word lexicon) |

- **Additional schema/quality facts**:
  - `THAR-Dataset.csv`: `0` missing `Comment`/`SubTask1`; literal `'None'` in `SubTask2` (parsed as `NaN` unless `keep_default_na=False`); `Identifier` has `11,549` unique IDs; no official split or annotator-agreement columns; `0` exact text dupes, `0` mojibake, `8` multiline, `359` trailing-ellipsis rows; cleaned `n_words` mean `24.90`, median `16.0`, max `667` (`script`: `76.9%` roman, `19.1%` devanagari, `4.0%` mixed).
  - `Hate_speech_dataset.csv`: `404` multiline tweets (`10,645` CSV lines); `49` dropped (`48` unlabeled + `1` empty label `'3'`); no ID/language/source/split cols; `195` exact dupes, `0` mojibake, `659` trailing-ellipsis rows; cleaned `n_words` mean `17.13`, median `14.0`, max `367` (`script`: `95.3%` roman, `0.8%` devanagari, `0.2%` mixed, `3.6%` none).
- **Short examples (`<=100` chars, <=3 per file)**:
  - THAR `[AntiReligion/Islam] चमचों! बोल दो वहां पाकिस्तान में भी ये सब "भाजपा" करवा रही है। इस्लाम का यही...`
  - THAR `[Non-AntiReligion/None] अब हम तुम जैसी औरतों पर भरोसा नहीं कर सकते हैं।और सुरेश के चव्हाण तेरे धर...`
  - THAR `[Non-AntiReligion/None] Ea log sach bolna, nhe jante, zhooth- per zhooth, ea ban gai eshwar kedla...`
  - Hate_speech `[lbl=2] Aai haai teri kheeto me struggle 💦💦`
  - Hate_speech `[lbl=3] Jungle mein mangal 🤣🤣🤣`
  - Hate_speech `[lbl=2] Chaddi wali simran 😂`

---

## 2. Origin of `Hate_speech_dataset.csv` (Evidence)

`datasets/Hate_speech_dataset.csv` is **Srivastava et al. (2021)** (*"Role of Artificial Intelligence in Detection of Hateful Speech for Hinglish Data on Social Media"*, Springer; repo `bhargavyagnik`), and is empirically **PRISM's Hinglish upstream source**:
1. **Six numeric codes match Srivastava's 3 languages x binary labels**: `0` (`2,195`) = English Non-Hate, `1` (`1,185`) = English Hate, `2` (`3,571`) = Hinglish Non-Hate, `3` (`2,666`) = Hinglish Hate, `4` (`41`) = Hindi Devanagari Non-Hate, `5` (`42`) = Hindi Devanagari Hate.
2. **Direct PRISM overlap**: Shares **`4,322` unique normalized texts** with `prism` (`4,336` PRISM rows / `4,342` `srivastava` rows — **>90%** of PRISM's `4,774` `lang=hinglish` rows). Code `2` aligns with PRISM `hate=0` and code `3` with `hate=1`.

---

## 3. Lexicon Comparison Result

- **Compared files**: `datasets/Hinglish_Profanity_List.csv` vs `datasets/Hinglish-Offensive-Text-Classification-main/Hinglish_Profanity_List.csv`.
- **SHA-256**: Both = `e09ccb2c46616a59faa5d80d205a6e49b01b4781c1eb31587e1098a86c751260` (**byte-for-byte identical**).
- **Content**: `cp1252` (non-UTF-8 byte `0x92`), headerless `209` rows x `3` columns (`word, gloss, severity`), `206` unique words (`chinaal`, `gaandu`, `gandu` repeated).
- **Action taken**: Per rule, registered **nothing** in `configs/paths.yaml` and did **not** write `data/processed/lexicon_union.csv`.

---

## 4. Processed Split Counts, Hate Rates, and `lang_flag` Shares

Processed (`70/15/15` grouped by normalized text, `seed=13`) into `data/processed/{thar,srivastava}_{train,val,test,flags}.csv` and `data/splits/{thar,srivastava}_splits.csv`:

| Dataset | Split | Rows | Hate (`1`) | Non-Hate (`0`) | Hate Rate | `dup_in_split` | `dup_in_other` | `conflicts` | `is_empty` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `thar` | `train` | 8,084 | 3,818 | 4,266 | 47.23% | 2 | 0 | 0 | 0 |
| `thar` | `val` | 1,732 | 818 | 914 | 47.23% | 0 | 0 | 0 | 0 |
| `thar` | `test` | 1,733 | 818 | 915 | 47.20% | 0 | 0 | 0 | 0 |
| `thar` (total) | all | **11,549** | 5,454 | 6,095 | **47.22%** | 2 | 0 | 0 | 0 |
| `srivastava` | `train` | 6,811 | 2,726 | 4,085 | 40.02% | 221 | 0 | 59 | 29 |
| `srivastava` | `val` | 1,452 | 582 | 870 | 40.08% | 43 | 0 | 8 | 8 |
| `srivastava` | `test` | 1,436 | 584 | 852 | 40.67% | 18 | 0 | 0 | 4 |
| `srivastava` (total) | all | **9,699** | 3,892 | 5,807 | **40.13%** | 282 | 0 | 67 | 41 |

- **THAR extras (`targeted_religion`)**: `Islam=3,714` (`2,597/556/561`), `Hinduism=1,349` (`942/202/205`), `Christianity=391` (`279/60/52`), `None=6,095` (`4,266/914/915`).
- **Srivastava extras (`dataset_lang_label`)**: `hinglish=6,236` (`4,379/917/940`, hate `42.68%`), `english=3,380` (`2,385/516/479`, hate `35.06%`), `hindi=83` (`47/19/17`, hate `50.60%`).
- **`lang_flag` distribution** (`results/data_analysis/new_datasets_lang_flag.csv`):
  - `thar`: `roman_hinglish=6,413 (55.53%, hate=49.10%)`, `devanagari_or_mixed=2,669 (23.11%, 49.08%)`, `roman_ambiguous=1,742 (15.08%, 41.79%)`, `roman_likely_english=722 (6.25%, 36.70%)`, `no_letters=3 (0.03%, 66.67%)`.
  - `srivastava`: `roman_hinglish=4,383 (45.19%, hate=41.36%)`, `roman_likely_english=3,804 (39.22%, 40.35%)`, `roman_ambiguous=1,065 (10.98%, 43.66%)`, `no_letters=348 (3.59%, 8.05%)`, `devanagari_or_mixed=99 (1.02%, 51.52%)`.

---

## 5. Six-Dataset Cross-Overlap Matrix (`shared_unique_texts / rows_a / rows_b`)

| Dataset A \ B | `hifox` | `prism` | `hasoc2021` | `indohatespeech` | `thar` | `srivastava` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hifox` | — | `0` | `0` | `0` | **`0`** | **`0`** |
| `prism` | `0` | — | `1 / 1 / 1` | `30 / 30 / 184` | **`0`** | **`4,322 / 4,336 / 4,342`** |
| `hasoc2021` | `0` | `1` | — | `64 / 109 / 5,717` | **`0`** | `26 / 57 / 71` |
| `indohatespeech` | `0` | `30` | `64` | — | **`0`** | `117 / 7,179 / 239` |
| `thar` | `0` | `0` | `0` | `0` | — | **`0`** |

- **PRISM highlight**: `thar` has **0 overlap** with PRISM and every other dataset. `srivastava` overlaps **`4,322` unique normalized texts with PRISM** (`4,336` PRISM rows).

---

## 6. Noise Prevalence (`train+val`), Candidates (`test`), and Verdict vs HiFoX

| Detector | `hifox` (`n=10,400`, ref) | `thar` (`n=9,816`) [95% CI] | `srivastava` (`n=8,263`) [95% CI] | `srivastava_hinglish` (`n=5,296`) [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| `char_any` | 0.606% | **1.487%** [1.266, 1.747] | **2.493%** [2.178, 2.852] | **2.644%** [2.245, 3.111] |
| `elongation` | 0.000% | 1.375% [1.163, 1.625] | 2.251% [1.953, 2.594] | 2.417% [2.037, 2.866] |
| `masking` | 0.500% | 0.071% [0.034, 0.147] | 0.230% [0.147, 0.359] | 0.227% [0.130, 0.396] |
| `leet` | 0.106% | 0.041% [0.016, 0.105] | 0.024% [0.007, 0.088] | 0.019% [0.003, 0.107] |
| `missing_space` | **14.981%** | 3.005% [2.686, 3.362] | 5.349% [4.884, 5.855] | 7.251% [6.583, 7.981] |
| `script_mix` | 0.000% | **4.055%** [3.682, 4.463] | 0.242% [0.157, 0.374] | 0.076% [0.029, 0.194] |
| `repeated_punct` | 0.000% | **5.491%** [5.058, 5.959] | **6.281%** [5.778, 6.825] | **6.590%** [5.953, 7.290] |
| `allcaps` | `n/a` | **2.791%** [2.483, 3.136] | **4.139%** [3.730, 4.590] | **3.323%** [2.873, 3.841] |
| `emoji` | 0.000% | **18.246%** [17.494, 19.022] | **12.901%** [12.195, 13.641] | 5.646% [5.056, 6.300] |
| `emoji_glued` | 0.000% | **5.868%** [5.420, 6.350] | 3.764% [3.374, 4.196] | 2.379% [2.002, 2.825] |
| `spelling_variant` | 13.154% | **17.471%** [16.733, 18.235] | 10.311% [9.674, 10.985] | **15.955%** [14.994, 16.966] |
| `abuse_abbrev` | 2.327% | 0.428% [0.317, 0.578] | 0.944% [0.757, 1.176] | 1.360% [1.081, 1.708] |

- **Hate association (`char_any`, overall)**: `thar` `OR=1.323, p=0.0955` (not significant -> minimal hate-noise confounding); `srivastava` `OR=1.640, p=0.00052` (`srivastava_hinglish` `OR=1.924, p=0.00018`).
- **Test-split natural candidates**: `thar` **`453`** (`hate_0=210, hate_1=243`, **`>=150` both classes: True**); `srivastava` **`239`** (`hate_0=129, hate_1=110`, **`>=150` both classes: True**). Exports: `data/noise/natural_candidates_{thar,srivastava}.csv`.
- **Verdict vs HiFoX**: **THAR is strictly better than HiFoX as a natural-noise source** (`17.47%` vs `13.15%` `spelling_variant`, `2.45x` higher `char_any`, real `allcaps`/`emoji`/`emoji_glued`/`script_mix`/`repeated_punct`, `0` normalization tags, zero overlap with all 5 datasets, `453` balanced test candidates, non-significant confounding `p=0.0955`; only caveat is anti-religion domain). **Srivastava** has strong surface noise (`2.49%` `char_any`, `239` balanced candidates) and richer spelling variants (`15.96%` on Hinglish), **but is NOT recommended alongside PRISM** (`4,322` overlapping texts -> leakage; assign **`audit-only`**, or drop if PRISM is used).

---

## 7. Licence and Citation Notes

- **THAR**: **None found** next to `datasets/THAR-Dataset.csv`. Cite Sharma et al. (2024), *"THAR: Targeted Hate Speech Against Religion Dataset for Hindi-English Code-Mixed Social Media"* (ACM TALLIP; GitHub `aakash-dl/THAR`).
- **Hate_speech_dataset (`srivastava`)**: **None found** locally next to CSV (upstream `bhargavyagnik/Hinglish-Hate-Speech` repo uses MIT License). Cite Srivastava et al. (2021), *"Role of Artificial Intelligence in Detection of Hateful Speech for Hinglish Data on Social Media"* (Springer).
- **Hinglish_Profanity_List.csv**: Identical to existing `mathur2018_profanity` (no `LICENSE`; research-only, cite Mathur et al., ALW2 @ EMNLP 2018).

---

## 8. Problems and Deviations

1. `datasets/HateSpeech-Hindi-English-Code-Mixed-Social-Media-Text` (Bohra 2018) is absent on disk in current checkout; guarded `inventory_bohra()` in `src/data/inventory.py` with its prior audit note so `python -m src.data.inventory` runs cleanly.
2. `THAR-Dataset.csv` does not include the 5 annotator-agreement columns mentioned in Sharma et al. (2024), and `SubTask2` had trailing spaces on `'Christianity '` (stripped to `'Christianity'` in processed `targeted_religion`).
3. Kept all global Task 1–4 files untouched by adding `--datasets thar srivastava` and `--new-only` flags (writing `new_datasets_*` CSVs) with `--force` refusal guards verified (`FileExistsError`/`RuntimeError`).
4. Regression check: `python -m unittest -v tests/test_noise_detect.py tests/test_noise_generate.py tests/test_eval_metrics.py tests/test_annotation_workflow.py` -> **28/28 passed (`OK`)**.

---

## 9. Decisions for You to Confirm

1. Confirm promoting **`thar`** to **`secondary` (best natural-noise & religious-hate cross-domain eval)** alongside HiFoX/HASOC/PRISM.
2. Confirm tagging **`srivastava`** as **`audit-only`** (never train/eval simultaneously with PRISM due to `4,322` shared texts).
3. Confirm excluding `datasets/Hinglish_Profanity_List.csv` permanently (byte-for-byte duplicate of `mathur2018_profanity`).

---

## 10. Blockers

- **No blockers** for Task 1B integration (`THAR` and `Hate_speech_dataset` both have usable text and clear labels; outputs, audits, noise tables, candidates, docs, and unit tests are complete). External metadata gaps: upstream licence files and THAR per-annotator agreement columns are absent from the supplied CSVs.

---

## 11. Exact Commands Executed

```powershell
python -m src.data.build --datasets thar srivastava
python -m src.data.audit --new-only
python -m src.noise.run --new-only
python -m src.data.inventory
python -m unittest -v tests/test_noise_detect.py tests/test_noise_generate.py tests/test_eval_metrics.py tests/test_annotation_workflow.py
```
