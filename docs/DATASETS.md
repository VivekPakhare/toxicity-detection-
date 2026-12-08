# Datasets & Lexical Resources

Summary of label definitions, split policy, and licence/usage notes for all datasets and resources in `datasets/`.

## Classification Datasets (Processed in `data/processed/`)

### 1. HiFoX (`datasets/HiFox_Dataset`)
- **Labels**:
  - `Hate`: `1` = genuine hate speech, `0` = non-hate.
  - `Fake`: `1` = fake narrative, `0` = non-fake.
  - `Target` (Task B): `I` = Individual, `O` = Organization, `R` = Religion, blank for non-hate.
  - `Severity` (Task B): `L` = Low, `M` = Medium, `H` = High, blank for non-hate.
- **Splits**: Official `Train` (`8,564`), `Val` (`1,836`), `Test` (`1,835`).
- **Licence / Usage**: `HiFox_Dataset/README.md` specifies `license: other` — Fair Use for academic/research purposes; **prior written permission from the authors is required before publishing** research using this dataset.

### 2. PRISM (`datasets/prism-hinglish-hate-speech`)
- **Labels**: `0` = non-hate, `1` = hate (plus `lang`: `english`, `hindi`, `hinglish`).
- **Splits**: Official cleaned `train` (`17,704`), `val` (`2,950`), `test` (`8,852`) from `data/{train,val,test}.csv`.
- **Licence / Usage**: `prism-hinglish-hate-speech/README.md` frontmatter specifies `license: mit` (no separate `LICENSE` file). Label quality unverified; see `results/data_analysis/prism_label_audit_sample.csv`.

### 3. HASOC 2021 Subtask 2 (`datasets/hasoc2021subtask2_essential`)
- **Labels** (`instructions.pdf`):
  - `NONE` (`NOT` in instructions): Non Hate-Offensive — tweet, comment, or reply contains no hate/offensive/profane content.
  - `HOF`: Hate and Offensive — contains hate/offensive/profane content itself or supports hate expressed in the parent tweet.
- **Splits**: Official `test` (`20` conversations, `2,092` tweets); official `train` (`37` conversations) split `85/15` by `conv_id` stratified across normalized `topic` (`seed=13`) into `train` (`31` convs, `2,564` tweets) and `val` (`6` convs, `255` tweets).
- **Licence / Usage**: `hasoc2021_train/data/instructions.pdf` footer states `Copyright © HASOC 2019`; no dedicated `LICENSE` file found.

### 4. Indo-HateSpeech (`datasets/indohatespeech_optional`)
- **Labels** (`Indo-HateSpeech/Readme.pdf`):
  - `HS0`: *"No Hateful"* (mapped to `hate=0`).
  - `HS1`: *"Hateful"* (mapped to `hate=1`).
  - `HSN`: *"Extreme Hateful"* (mapped to `hate=1`; `label_original` preserved for optional filtering or severity analysis).
- **Splits**: `1,360` blank `HS0` comments dropped; remaining `76,566` rows (`73,868` `HS0+HS1` + `2,698` `HSN`) split `70/15/15` stratified and grouped by normalized text (`seed=13`).
- **Licence / Usage**: **None found** in the dataset folder (`Readme.pdf` documents columns only).

### 5. Srivastava et al. Hinglish Hate Speech (`Hate_speech_dataset.csv`)
- **Provenance**: Srivastava et al., *"Role of Artificial Intelligence in Detection of Hateful Speech for Hinglish Data on Social Media"* (`bhargavyagnik/Hateful_speech_Hinglish_social_media_Paper`).
- **Labels**: Multi-language 6-class encoding mapped to binary toxicity + `lang_source`:
  - `0` (`english`, `2,195`) / `2` (`hinglish`, `3,571`) / `4` (`hindi`, `41`) -> `hate=0` (Non-Hate).
  - `1` (`english`, `1,185`) / `3` (`hinglish`, `2,666`) / `5` (`hindi`, `42`) -> `hate=1` (Hate).
  - `48` blank-label rows, `5` empty comments, and `30` `#NAME?` spreadsheet error rows (`79` union dropped) -> `9,669` usable rows.
- **Splits**: Grouped `70/15/15` split (`seed=13`) by normalized text, stratified by `(hate, lang_source)`.
- **PRISM Overlap Warning**: Overlaps PRISM (`prism_cleaned.csv`, `hate_speech_tsv`) on `3,519` normalized texts (`2,233` `label=2 -> 0`, `1,286` `label=3 -> 1`) and `4,322` with social-stripped normalization (`1,289` in `prism_test`). Do not pool `srivastava` train/val with `prism` test without deduplicating.
- **Licence / Usage**: **None found** in repository (check upstream GitHub repo).

---

## Separate-Task Classification Datasets (Excluded from Generic Binary `hate`)

### 6. THAR — Targeted Hate Speech Against Religion (`THAR-Dataset.csv`)
- **Provenance**: Sharma, Singh, & Singh (2024), *THAR: Targeted Hate Speech Against Religion* (`ACM TALLIP` / `aakash-dl/THAR`).
- **Task & Labels** (`11,549` rows, `0` missing, `0` exact duplicates):
  - `SubTask1`: `Non-AntiReligion` (`6,095`) vs `AntiReligion` (`5,454`).
  - `SubTask2`: `None` (`6,095`), `Islam` (`3,714`), `Hinduism` (`1,349`), `Christianity` (`391`; raw CSV has trailing space `'Christianity '`).
- **Compatibility Decision**: **Excluded from generic binary `hate=0/1` comparisons.** `Non-AntiReligion` includes non-religious abuse/toxicity, so collapsing `SubTask1` into generic `hate` is invalid. Processed under a task-specific schema (`dataset, split, id, text, subtask1, subtask2, label_original`) with grouped `70/15/15` split (`seed=13`) stratified by `subtask2`.
- **Licence / Usage**: **None found** in repository (check upstream paper/GitHub repo).

---

## Excluded / Incomplete Datasets

### 7. Bohra et al. 2018 (`datasets/pending/HateSpeech-Hindi-English-Code-Mixed-Social-Media-Text`)
- **Status**: **Blocked (IDs only)** — `id_annotated.tsv` (`4,114` rows) contains only Twitter IDs and labels (`Normal Speech` / `Hate Speech`) with no tweet text or word-level language tags.
- **Licence / Usage**: `LICENSE` (GNU GPLv3); `README.md` states tweet text must be requested from `deepanshuvijay01995@gmail.com`.

---

## Lexical Resources (Not Datasets)

### 8. Mathur et al. 2018 Profanity Lexicon (`datasets/Hinglish-Offensive-Text-Classification-main`)
- **Contents**: `Hinglish_Profanity_List.csv` (`209` rows, `206` unique words, `119` glosses, `1`–`10` severity); processed to `data/processed/lexicon_mathur2018.csv`. No tweet text is present (tweets available on request only).
- **Duplicate Check**: Root `Hinglish_Profanity_List.csv` (`3,929` bytes, SHA-256 `e09ccb2c46616a59faa5d80d205a6e49b01b4781c1eb31587e1098a86c751260`) is **byte-for-byte identical** to `datasets/Hinglish-Offensive-Text-Classification-main/Hinglish_Profanity_List.csv`; kept non-duplicated under `resources.mathur2018_profanity`.
- **Licence / Usage**: No `LICENSE` file found. `README.md` restricts use to research purposes and requires citing Mathur et al. (ALW2 Workshop at EMNLP 2018, `W18-5118`).
