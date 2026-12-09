# Data Audit Report

Generated from `python -m src.data.build --all` and `python -m src.data.audit --all` (seed `13`). Summary tables live in `results/data_analysis/`.

> Note: `lang_flag` (`devanagari_or_mixed`, `roman_hinglish`, `roman_ambiguous`, `roman_likely_english`, `no_letters`) is a heuristic based on Unicode script counts and `configs/hindi_roman_words.txt`, **not** a language-ID model.

---

## 1. HiFoX (`hifox`)

- **Source**: Hugging Face `yashbleh/HiFox_Dataset` (`datasets/HiFox_Dataset`).
- **Size**: `12,235` rows across Task A and Task B (`0` unmatched IDs between Task A and Task B; `0` multiline tweets; `README.md` reports `12,238` because it counted the 3 CSV header lines).
- **Splits**: Official splits preserved — `train`: `8,564` (hate `43.96%`), `val`: `1,836` (hate `43.95%`), `test`: `1,835` (hate `43.92%`).
- **Label definition (dataset's own words, `HiFox_Dataset/README.md`)**:
  - `Hate`: *"Binary label indicating the presence of genuine hate speech (`1` for Hate, `0` for Non-Hate)."*
  - `Fake`: *"Binary label indicating the presence of a fake narrative (`1` for Fake, `0` for Non-Fake)."*
  - `Target`: *"`I`: Individual, `O`: Organization, `R`: Religion (Blank for non-hateful instances)."*
  - `Severity`: *"`L`: Low, `M`: Medium, `H`: High (Blank for non-hateful instances)."*
- **Text present**: Yes (`Tweet` column; mean `36.2` words / `191.4` chars).
- **Preprocessing already applied**: Fully lowercased (`0` non-lowercase rows), `0` URLs, `0` `@handles`, `3` `#hashtags`. User mentions and emojis are replaced with angle-bracket placeholders: `40.43%` (`4,947`) contain `<user>`, `11.63%` (`1,423`) contain emoji/other tags like `<laugh>`, `<anger>`, `<sad>`, `<request>` (`47.76%` / `5,844` have any `<...>` tag).
- **Problems found**:
  - Heuristic `lang_flag`: `95.28%` (`11,657`) `roman_hinglish`, `2.55%` (`312`) `roman_ambiguous`, `2.17%` (`266`) `roman_likely_english`, `0` `devanagari_or_mixed`, `0` `no_letters`.
  - Stopword spot-check: `13` rows with `>=2` Indonesian stopwords, `8` rows with `>=2` Portuguese stopwords (negligible).
  - Duplicates: `30` `dup_in_split` (`24` train, `4` val, `2` test), `24` `dup_in_other_split` (`15` train, `6` val, `3` test), `0` label conflicts, `0` cross-dataset overlap.
  - Because `<user>` and emoji tags are already normalized and text is 100% lowercase, HiFoX tests clean/pre-normalized Romanized Hinglish rather than raw emoji/casing noise.

---

## 2. PRISM (`prism`)

- **Source**: Hugging Face `pankajbiswas6/prism-hinglish-hate-speech` (`datasets/prism-hinglish-hate-speech/data/{train,val,test}.csv`).
- **Size**: `29,506` rows in the canonical cleaned split files (`prism_cleaned.csv` has `29,550` pre-dedup rows and was not used).
- **Splits**: Official splits preserved — `train`: `17,704` (hate `46.46%`), `val`: `2,950` (hate `46.44%`), `test`: `8,852` (hate `46.45%`).
- **Label definition (dataset's own words, `prism-hinglish-hate-speech/README.md`)**:
  - *"Binary classification — Labels: `0` = non-hate, `1` = hate."*
- **Text present**: Yes (`text` column; mean `28.3` words / `148.3` chars).
- **Preprocessing already applied**: `README.md` states *"Lowercasing; removal of URLs, mentions, and hashtags; elongated-word and whitespace normalization; duplicate removal."* Empirically, `0` URLs and `0` `<...>` tags appear, **but** `3,951` non-lowercase rows, `505` `@handles`, and `309` `#hashtags` remain in `train/val/test.csv`.
- **Problems found**:
  - Mixed languages: `lang` column contains `english` (`14,994`), `hindi` (`9,738`), and `hinglish` (`4,774`: `2,881` train / `38.77%` hate, `486` val / `38.07%` hate, `1,407` test / `39.87%` hate).
  - Heuristic `lang_flag` overall: `52.21%` `roman_likely_english`, `33.00%` `devanagari_or_mixed`, `12.09%` (`3,567`) `roman_hinglish`, `2.68%` `roman_ambiguous`, `0.02%` (`5`) `no_letters`.
  - `3` `is_empty` rows after cleaning, `10` `dup_in_split`, `18` `dup_in_other_split`, `8` `label_conflict` rows.
  - Label quality is unverified; `150` `lang=hinglish` rows exported to `results/data_analysis/prism_label_audit_sample.csv` for human review.

---

## 3. HASOC 2021 Subtask 2 (`hasoc2021`)

- **Source**: HASOC 2021 ICHCL Subtask 2 (`datasets/hasoc2021subtask2_essential`).
- **Size**: `4,911` tweets across `57` conversation trees (`57` parents, `3,203` comments, `1,651` replies).
- **Splits**: Official `test` kept (`2,092` tweets, `20` conversations, hate `49.57%`). Official `train` (`37` conversations) split by `conv_id` stratified across `topic` (`seed=13`) into `train`: `2,564` tweets (`31` conversations, hate `45.83%`) and `val`: `255` tweets (`6` conversations, hate `52.55%`). All 5 train topics (`bantwitter`, `casteism` merged from `casteism`/`castesism`, `charlie hebdo`, `covid crisis`, `indian politics`) appear in both `train` and `val`.
- **Label definition (dataset's own words, `hasoc2021_train/data/instructions.pdf`)**:
  - *"`(NOT)` Non Hate-Offensive - This tweet, comment, or reply does not contain any Hate speech, profane, offensive content."* (Encoded as `NONE` in `labels.json`.)
  - *"`(HOF)` Hate and Offensive - This tweet, comment, or reply contains Hate, offensive, and profane content in itself or supports hate expressed in the parent tweet."*
- **Text present**: Yes (`tweet` key in `data.json`; mean `14.9` words / `79.2` chars).
- **Preprocessing already applied**: None (`4,644` mixed-case rows, `4,858` `@handles`, `373` URLs, `292` `#hashtags`, native emojis/Devanagari preserved).
- **Problems found**:
  - `41` rows (`20` train, `2` val, `19` test) are `is_empty` after stripping URLs/@handles/#hashtags (typically reply tweets whose HOF/NONE label depends on the parent tweet context).
  - Heuristic `lang_flag`: `58.89%` (`2,892`) `roman_likely_english`, `18.18%` (`893`) `devanagari_or_mixed`, `13.46%` (`661`) `roman_hinglish`, `6.17%` (`303`) `roman_ambiguous`, `3.30%` (`162`) `no_letters`.
  - `37` `dup_in_split`, `4` `dup_in_other_split`, `6` `label_conflict` rows (short generic replies like `"good"`).
  - Small validation set (`6` conversations / `255` tweets) and conversation-dependent labels (`HOF` via supporting an abusive parent).

---

## 4. Indo-HateSpeech (`indohatespeech`)

- **Source**: Mendeley Indo-HateSpeech (`datasets/indohatespeech_optional/Indo-HateSpeech/Indo-HateSpeech_Dataset.xlsx`).
- **Size**: `77,926` raw rows; `1,360` blank comments (all `HS0`) dropped -> **`76,566`** usable rows (`62,834` `HS0` + `11,034` `HS1` = `73,868`, matching Kar et al.; plus `2,698` `HSN`).
- **Splits**: No official splits; created `70/15/15` stratified split (`seed=13`) grouped by normalized text so duplicates never span splits — `train`: `55,239` (hate `17.26%`), `val`: `10,969` (hate `19.35%`), `test`: `10,358` (hate `20.06%`).
- **Label definition (dataset's own words, `Indo-HateSpeech/Readme.pdf`)**:
  - *"`HS0` means No Hateful"* (mapped to `0`).
  - *"`HS1` means Hateful"* (mapped to `1`).
  - *"`HSN` means Extreme Hateful"* (mapped to `1` since it is explicitly defined as extreme hateful toxicity; `label_original` retained so `HSN` can be filtered out or modeled as severity if desired).
- **Text present**: Yes (`Comment` column; mean `6.9` words / `34.3` chars, median `4`–`5` words).
- **Preprocessing already applied**: None (`48,392` mixed-case rows, `7,026` `@handles`, `583` `#hashtags`, `42` URLs). Raw Excel `Label` cells had literal wrapping single quotes (`'HS0'`, `'HS1'`, `'HSN'`), which were stripped.
- **Problems found**:
  - Heavy within-split duplication: `24,256` (`31.68%`) `dup_in_split` rows (`0` `dup_in_other_split` leakage thanks to grouped splitting).
  - `15,486` (`20.23%`) `no_letters` rows (emoji/punctuation-only comments, `99.97%` `HS0` with only `5` `hate=1` rows) and `2,391` `is_empty` rows.
  - `150` `label_conflict` rows; `devanagari_or_mixed` (`8,542` rows) has only `2.35%` hate rate vs. `28.52%` on `roman_hinglish`.
  - Cross-dataset overlap: `64` unique normalized texts shared with HASOC match `5,717` rows in Indo-HateSpeech (mostly short generic comments); `30` shared with PRISM (`184` rows in Indo-HateSpeech).

---

## 5. THAR (`thar`, Task 1B)

- **Source**: YouTube Targeted Hate Speech Against Religion (`datasets/THAR-Dataset.csv`, Sharma et al., 2024 ACM TALLIP / `aakash-dl/THAR`).
- **Size**: `11,549` usable rows (`0` dropped, `0` empty rows). SubTask1: `Non-AntiReligion=6,095`, `AntiReligion=5,454` (`47.22%` hate). SubTask2 (`targeted_religion`): `Islam=3,714`, `Hinduism=1,349`, `Christianity=391`, `None=6,095`.
- **Splits**: No official splits in CSV; created `70/15/15` stratified split (`seed=13`) grouped by normalized text — `train`: `8,084` (hate `47.23%`), `val`: `1,732` (hate `47.23%`), `test`: `1,733` (hate `47.20%`).
- **Label definition (dataset's own columns, `THAR-Dataset.csv`)**:
  - `SubTask1 == "Non-AntiReligion"` mapped to `hate=0`.
  - `SubTask1 == "AntiReligion"` mapped to `hate=1`.
  - `SubTask2` preserved as `targeted_religion` (trailing whitespace stripped on `'Christianity '`).
- **Text present**: Yes (`Comment` column; cleaned `n_words` mean `24.7–26.2`, median `16.0`, `n_chars` mean `123.1–131.4`).
- **Preprocessing already applied**: Minimal raw social noise (`2,801` / `24.25%` lowercase-only, `2,093` / `18.12%` Unicode emoji, `12` `@handles`, `17` `#hashtags`, `0` URLs, `0` angle-bracket tags).
- **Script & `lang_flag` distribution**: `roman_hinglish=55.53%`, `devanagari_or_mixed=23.11%`, `roman_ambiguous=15.08%`, `roman_likely_english=6.25%`, `no_letters=0.03%`.
- **Problems & findings**:
  - Cleanest natural-noise profile of any dataset in the project (`17.47%` `spelling_variant`, `1.49%` `char_any`, `2.79%` `allcaps`, `18.25%` `emoji`, `5.87%` `emoji_glued`, `4.06%` `script_mix`), `0` label conflicts, `0` cross-split duplicates, and non-significant hate-noise Fisher association (`OR=1.323, p=0.0955`).
  - **Zero** overlap (`0` shared normalized texts) with all 5 other labelled datasets (`hifox`, `prism`, `hasoc2021`, `indohatespeech`, `srivastava`).
  - Domain is scoped specifically to targeted religious hate, and annotator-agreement columns mentioned in the paper are absent from `THAR-Dataset.csv`.

---

## 6. Srivastava et al. 2021 (`srivastava` / `Hate_speech_dataset.csv`, Task 1B)

- **Source**: Unattributed Kaggle/GitHub compilation (`datasets/Hate_speech_dataset.csv`), identified empirically as **Srivastava et al. (2021)** (*"Role of Artificial Intelligence in Detection of Hateful Speech for Hinglish Data on Social Media"*, Springer; repo `bhargavyagnik`).
- **Size**: `9,748` raw rows -> `49` dropped (`48` missing labels + `1` empty comment with label `'3'`) -> **`9,699`** usable rows (`5,807` non-hate / `3,892` hate, `40.13%` hate).
- **Splits**: No official splits; created `70/15/15` stratified split (`seed=13`) grouped by normalized text — `train`: `6,811` (`40.02%` hate), `val`: `1,452` (`40.08%` hate), `test`: `1,436` (`40.67%` hate).
- **Label definition & evidence**: Integer string codes `0..5` arranged in contiguous index blocks match Srivastava et al.'s three languages × binary labels (`dataset_lang_label`): `0`=English Non-Hate (`2,195`), `1`=English Hate (`1,185`), `2`=Hinglish Non-Hate (`3,571`), `3`=Hinglish Hate (`2,665` usable), `4`=Hindi Devanagari Non-Hate (`41`), `5`=Hindi Devanagari Hate (`42`).
- **Text present**: Yes (`comment` column; cleaned `n_words` mean `17.1–17.4`, median `14.0`).
- **Preprocessing already applied**: None (`13.91%` lowercase-only, `6.67%` `@handles`, `4.16%` `#hashtags`, `3.73%` URLs, `12.74%` Unicode emoji, `0` angle-bracket tags).
- **Problems found**:
  - **Critical overlap with PRISM**: `4,322` unique normalized texts are shared between `srivastava` and `prism` (`4,336` PRISM rows / `4,342` `srivastava` rows — over `90%` of PRISM's `4,774` `lang=hinglish` rows, with `99.9%` label agreement on shared Hinglish items). Mixing `srivastava` and `prism` across train/test causes severe leakage.
  - `282` within-split duplicate rows, `67` `label_conflict` rows, `41` `is_empty` rows after tag/social cleaning, and `348` (`3.59%`) `no_letters` rows (`8.05%` hate rate).

---

## Comparison Table

| dataset | rows | splits | hate rate | share of `roman_hinglish` | duplicates / leakage | main issues | recommended role |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| HiFoX | 12,235 | official (`8,564 / 1,836 / 1,835`) | 43.96% | 95.28% | 30 in-split, 24 cross-split, 0 conflicts | Pre-normalized (`<user>`, `<laugh>`, 100% lowercase); Fair Use permission needed to publish | **primary** |
| PRISM | 29,506 | official (`17,704 / 2,950 / 8,852`) | 46.45% (`38.98%` in `lang=hinglish`) | 12.09% (`74.72%` est. in Hinglish subset) | 10 in-split, 18 cross-split, 8 conflicts | Mixed EN/HI/Hinglish; incomplete preprocessing; unverified label quality; `4,322` overlap with `srivastava` | **secondary** (Hinglish subset after human audit) |
| HASOC 2021 | 4,911 | `train 2,564 / val 255 / test 2,092` (conv-grouped) | 47.77% | 13.46% | 37 in-split, 4 cross-split, 6 conflicts | Small val (`6` convs); context-dependent labels; many English/short replies | **secondary** (real noise & context eval) |
| Indo-HateSpeech | 76,566 | `55,239 / 10,969 / 10,358` (norm-grouped) | 17.93% | 17.42% | 24,256 in-split (`31.7%`), 0 cross-split, 150 conflicts | Massive spam/duplication; `20.2%` `no_letters`; `HSN` vs `73,868` confirmation needed; no licence | **audit-only** |
| THAR | 11,549 | `8,084 / 1,732 / 1,733` (norm-grouped) | 47.22% | 55.53% (`+23.11%` devanagari/mixed) | 2 in-split, 0 cross-split, 0 conflicts | Scoped to anti-religious hate; annotator agreement columns absent in CSV; no local licence file | **secondary** (best natural-noise eval; zero overlap) |
| Srivastava (`Hate_speech_dataset`) | 9,699 | `6,811 / 1,452 / 1,436` (norm-grouped) | 40.13% (`42.68%` in Hinglish) | 45.19% | 282 in-split, 0 cross-split, 67 conflicts; `4,322` shared with PRISM | `>90%` Hinglish overlap with PRISM (leakage risk); 49 dropped rows; unattributed CSV | **audit-only** (drop if PRISM kept) |
