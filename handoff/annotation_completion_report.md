# Annotation Completion & Uncertainty Summary Report

- **Date:** 2026-12-09
- **Branch / Commit Inspected:** `b1` (HEAD `50d4a48`, working tree uncommitted)
- **Reviewer Tag Used in Sheets:** `ai_review_2026-12-09`
- **Provenance Notice (Important):** All 788 completed rows in Tasks A, B, and C below were produced during an AI-assisted linguistic review (`annotator = "ai_review_2026-12-09"`). They are **AI-reviewed pre-annotations**, **not** independent human-verified gold annotations. No second-annotator entries in `annotation/double_annotation/*_annotator2.csv` were populated (`both_annotated = 0`), and no inter-annotator agreement statistics were fabricated.
- **Source Data Integrity:** Raw/source files under `data/`, `results/`, and `datasets/` were **not modified** (`git diff --name-only -- data/ results/ datasets/` returned empty). Original `text`, `hate`, `detectors_fired`, `canonical_suggested`, `double_annotate`, IDs, and row orderings were preserved in every file, with pre-edit copies backed up under `annotation/backups/`.

---

## 1. Overall Completion Summary

| Task ID | Task | Sheet Path | Total Rows | Reviewed (`ai_review_2026-12-09`) | Double-Annotate Rows (`annotator2`) | Status in `tracker.csv` |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `A1_natural_hasoc2021` | Natural-noise canonicalization (HASOC 2021) | `annotation/tasks/natural_annotation_hasoc2021.csv` | 120 | 120 (100.0%) | 20 (`0` completed) | `COMPLETE` (pre-review) |
| `A2_natural_hifox` | Natural-noise canonicalization (HiFoX) | `annotation/tasks/natural_annotation_hifox.csv` | 120 | 120 (100.0%) | 20 (`0` completed) | `COMPLETE` (pre-review) |
| `A3_natural_indohatespeech` | Natural-noise canonicalization (Indo-HateSpeech) | `annotation/tasks/natural_annotation_indohatespeech.csv` | 120 | 120 (100.0%) | 20 (`0` completed) | `COMPLETE` (pre-review) |
| `B_generator_validation` | Synthetic generator pair validation | `annotation/tasks/generator_validation_sample.csv` | 180 | 180 (100.0%) | — | `COMPLETE` (pre-review) |
| `C_detector_validation` | Noise detector validation | `annotation/tasks/detector_check_sample.csv` | 248 | 248 (100.0%) | — | `COMPLETE` (pre-review) |
| `D_prism_label_audit` | PRISM Hinglish label audit | `annotation/tasks/prism_label_audit_sample.csv` | 150 | 0 (0.0%) | — | `NOT_STARTED` |
| `E1_variants_hasoc2021` | Spelling-variant curation (HASOC 2021) | `annotation/tasks/variant_candidates_v2_hasoc2021.csv` | 232 | 0 (0.0%) | — | `NOT_STARTED` |
| `E2_variants_hifox` | Spelling-variant curation (HiFoX) | `annotation/tasks/variant_candidates_v2_hifox.csv` | 478 | 0 (0.0%) | — | `NOT_STARTED` |
| `E3_variants_indohatespeech` | Spelling-variant curation (Indo-HateSpeech) | `annotation/tasks/variant_candidates_v2_indohatespeech.csv` | 527 | 0 (0.0%) | — | `NOT_STARTED` |
| `E4_variants_prism` | Spelling-variant curation (PRISM) | `annotation/tasks/variant_candidates_v2_prism.csv` | 540 | 0 (0.0%) | — | `NOT_STARTED` |
| **Total** | **10 sheets** | — | **2,715** | **788 (29.0% overall)** | **60 (`0` completed)** | **5 reviewed / 5 pending** |

---

## 2. Task C: Detector Validation (`annotation/tasks/detector_check_sample.csv`)

- **Total rows reviewed:** `248 / 248` (`correct = 233` [94.0%], `incorrect = 8` [3.2%], `uncertain = 7` [2.8%]).

### 2.1 Breakdown by `(dataset, detector)`

| Dataset | Detector | Correct | Incorrect | Uncertain | Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `hasoc2021` | `elongation` | 10 | 1 | 1 | 12 |
| `hasoc2021` | `emoji_glued` | 15 | 0 | 0 | 15 |
| `hasoc2021` | `masking` | 13 | 2 | 0 | 15 |
| `hasoc2021` | `missing_space` | 12 | 2 | 1 | 15 |
| `hasoc2021` | `script_mix` | 15 | 0 | 0 | 15 |
| `hasoc2021` | `spelling_variant` | 15 | 0 | 0 | 15 |
| `hifox` | `leet` | 10 | 0 | 1 | 11 |
| `hifox` | `masking` | 13 | 2 | 0 | 15 |
| `hifox` | `missing_space` | 15 | 0 | 0 | 15 |
| `hifox` | `spelling_variant` | 15 | 0 | 0 | 15 |
| `indohatespeech` | `elongation` | 13 | 0 | 2 | 15 |
| `indohatespeech` | `emoji_glued` | 15 | 0 | 0 | 15 |
| `indohatespeech` | `leet` | 15 | 0 | 0 | 15 |
| `indohatespeech` | `masking` | 13 | 0 | 2 | 15 |
| `indohatespeech` | `missing_space` | 14 | 1 | 0 | 15 |
| `indohatespeech` | `script_mix` | 15 | 0 | 0 | 15 |
| `indohatespeech` | `spelling_variant` | 15 | 0 | 0 | 15 |
| **Total** | — | **233** | **8** | **7** | **248** |

### 2.2 Invalid / False-Positive Detector Cases (`8` rows)

| Dataset | ID | Detector | Matched Span | Reason |
| :--- | :--- | :--- | :--- | :--- |
| `hifox` | `4095` | `masking` | `by*umar` | Journalist byline/separator artifact, not profanity masking |
| `hifox` | `4092` | `masking` | `by*umar` | Journalist byline/separator artifact, not profanity masking |
| `hasoc2021` | `1395757011359256581` | `elongation` | `MMM` | Acronym/initialism (`Mr. MMM`), not character elongation |
| `hasoc2021` | `1386230100585160705` | `masking` | `kit*` | Typo-correction asterisk (`kit* plz read kith`), not masking |
| `hasoc2021` | `1395734769464344582` | `masking` | `No*` | Correction/footnote marker, not profanity masking |
| `hasoc2021` | `1392843008471560200` | `missing_space` | `Ash!n` | Leet `!` -> `i` inside name, not missing space after punctuation |
| `hasoc2021` | `1392874555031449602` | `missing_space` | `H!ndutva` | Leet `!` -> `i` obfuscation, not missing space after punctuation |
| `indohatespeech` | `indo_27041` | `missing_space` | `r.shindes` | Dotted initial/handle-style name (`.r.shindes`), not sentence punctuation |

### 2.3 Uncertain Detector Cases Requiring Manual Review (`7` rows)

| Dataset | ID | Detector | Matched Span | Uncertainty Reason |
| :--- | :--- | :--- | :--- | :--- |
| `hifox` | `3465` | `leet` | `h0o` | Ambiguous between accidental `0`/`o` typo and deliberate leet |
| `hasoc2021` | `1392723316142592011` | `elongation` | `trrrorist` | Drops `e` and triples `r`; likely keyboard typo vs deliberate elongation |
| `hasoc2021` | `1397136574874222593` | `missing_space` | `N.Korea; everywhere,from` | Mixed span: `everywhere,from` is true missing space, `N.Korea` is standard abbreviation |
| `indohatespeech` | `indo_08396` | `elongation` | `ilhaaan` | Possible personal name/handle (`.ilhaaan`) vs expressive elongation |
| `indohatespeech` | `indo_55523` | `elongation` | `Opiiin` | Likely phonetic typo for `open`/`opinion` vs deliberate elongation |
| `indohatespeech` | `indo_72550` | `masking` | `pe***` | Plausible censoring, but intended target word cannot be established |
| `indohatespeech` | `indo_72605` | `masking` | `p****l` | Plausible censoring (`paagal` vs profanity unclear from context) |

---

## 3. Task B: Synthetic Generator Validation (`annotation/tasks/generator_validation_sample.csv`)

- **Total pairs reviewed:** `180 / 180` (`9` noise types x `20` pairs each).
- **Overall distribution:**
  - `readable`: `yes = 145` (80.6%), `uncertain = 28` (15.6%), `no = 7` (3.9%)
  - `meaning_preserved`: `yes = 132` (73.3%), `uncertain = 48` (26.7%), `no = 0` (0.0%)
  - `realistic`: `yes = 57` (31.7%), `uncertain = 36` (20.0%), `no = 87` (48.3%)

### 3.1 Breakdown by `noise_type`

| Noise Type | Rows | Readable (`yes` / `unc` / `no`) | Meaning Preserved (`yes` / `unc` / `no`) | Realistic (`yes` / `unc` / `no`) |
| :--- | ---: | :---: | :---: | :---: |
| `elongation` | 20 | 20 / 0 / 0 | 20 / 0 / 0 | 4 / 11 / 5 |
| `emoji` | 20 | 20 / 0 / 0 | 4 / 16 / 0 | 0 / 4 / 16 |
| `leet` | 20 | 20 / 0 / 0 | 20 / 0 / 0 | 0 / 6 / 14 |
| `masking` | 20 | 20 / 0 / 0 | 20 / 0 / 0 | 15 / 0 / 5 |
| `missing_space` | 20 | 14 / 6 / 0 | 20 / 0 / 0 | 5 / 9 / 6 |
| `mixed` | 20 | 3 / 11 / 6 | 3 / 17 / 0 | 0 / 3 / 17 |
| `punct_repeat` | 20 | 20 / 0 / 0 | 15 / 5 / 0 | 14 / 1 / 5 |
| `script_mix` | 20 | 20 / 0 / 0 | 18 / 2 / 0 | 18 / 0 / 2 |
| `spelling_variation` | 20 | 8 / 11 / 1 | 12 / 8 / 0 | 1 / 2 / 17 |
| **Total** | **180** | **145 / 28 / 7** | **132 / 48 / 0** | **57 / 36 / 87** |

### 3.2 Key Generator Quality Findings

1. **`emoji` & `mixed` (HiFoX artifact / realism defect):** Random sentiment emoji injection placed unrelated/contradictory emojis mid-clause or mid-sentence on HiFoX lowercase text (where emojis do not match the corpus style), lowering `meaning_preserved` (`16` uncertain) and `realistic` (`16` no).
2. **`spelling_variation` & `mixed` (proper noun & function word corruption):** Algorithmic vowel-dropping/corruptions (`krchi`, `sndh`, `owsi`, `mdi`, `lhre`, etc.) severely degraded readability (`11` uncertain, `1` no) and realism (`17` no).
3. **`masking` (false profanity targets):** Masked benign Hindi words such as `kaat`, `dum`, and `chup` across 5 pairs (`realistic = no`).
4. **`script_mix` (homograph mistransliteration):** On IDs `31` and `1005`, Roman Hindi `main` ("in") was transliterated into Devanagari `मैं` ("I"), altering grammatical sense (`meaning_preserved = uncertain`, `realistic = no`).
5. **`punct_repeat` (question-mark mismatch):** Appended `????` to declarative statements or URLs in 5 rows, shifting pragmatics (`meaning_preserved = uncertain`, `realistic = no`).
6. **`leet` & `elongation` (over-density):** Simultaneous leet substitution across function words (`14` `realistic = no` for `leet`) or stretching uncommon consonants/proper tokens reduces social-media realism even when readable.

---

## 4. Task A: Natural-Noise Canonicalization (`annotation/tasks/natural_annotation_*.csv`)

- **Total rows reviewed:** `360 / 360` (`120` per dataset).

### 4.1 Canonicalization & Review Statistics

| Dataset | Total Rows | Changed vs `canonical_suggested` | Unchanged vs Orig `text` | Flagged Uncertain / Manual Review | `double_annotate=1` Rows |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `hasoc2021` | 120 | 58 | 41 | 8 | 20 |
| `hifox` | 120 | 24 | 3 | 15 | 20 |
| `indohatespeech` | 120 | 98 | 8 | 3 | 20 |
| **Total** | **360** | **180** | **52** | **26** | **60** |

### 4.2 Summary of Canonicalization Decisions

1. **Separated glued emojis (`95+` rows across HASOC & Indo-HateSpeech):** Added whitespace around glued emojis when adjacent to words (`word😀` -> `word 😀`), leaving sentence wording and punctuation semantics intact.
2. **Corrected systematic `canonical_suggested` bugs:** Fixed over-aggressive or incorrect rule suggestions in `canonical_suggested`, including `controllled -> controlled`, `jaaan -> jaan`, `surrrrr -> suar` (suggested `sur`), and missed elongations (`sharmaaa -> sharma`, `Kawweee -> Kawwe`).
3. **Normalized unambiguous SMS/Hinglish variants:** Standardized clear orthographic noise (`nhi -> nahi`, `kyon/kyu -> kyun`, `bahot/bohot -> bahut`, `bht -> bahut`, `h -> hai`, `acha/achha -> accha`, `rhi -> rahi`, `$uwar -> suwar`, leet/elongated slurs) while preserving grammar, inflection, and register.
4. **Preserved valid linguistic/corpus phenomena:** Kept Devanagari segments, dialect/regional forms (Marathi/Punjabi tokens), URLs/handles, punctuation-masked tokens (`chu,,,,,ya`, `गल**`), and HiFoX upstream redaction placeholders (`without`) unchanged rather than guessing redacted terms.

### 4.3 Flagged Uncertain / Manual-Review Natural Rows (`26` rows)

- **`hasoc2021` (`8` IDs):** `1414071373631168516`, `1398502104583458817`, `1399053136703102980`, `1395662296769196033`, `1398600866374901762`, `1399004755066720259`, `1396058998047002625`, `1399214601632292870` (censored Devanagari `गल**`, punctuation-masked slurs, emoji metaphor/grammatical mismatch, truncated/ambiguous phrasing).
- **`hifox` (`15` IDs):** `2855`, `9181`, `6593`, `7494`, `1020`, `2693`, `9732`, `617`, `5768`, `2367`, `7182`, `3514`, `6075`, `431`, `1881` (mostly HiFoX upstream `without` redaction placeholders that must not be hallucinated, plus uncertain proper/slang context).
- **`indohatespeech` (`3` IDs):** `indo_52286`, `indo_23589`, `indo_16486` (ambiguous merged tokens such as `Aapkapila` and truncated/contextual slang).

---

## 5. Double-Annotation & Remaining Manual-Review Work

### 5.1 Independent Second Review Required (`double_annotate = 1`, `60` rows)

All `60` `double_annotate = 1` rows (`20` per Task A dataset) retain `double_annotate = 1` and a note marker in `annotation/tasks/natural_annotation_*.csv`, and have dedicated blank sheets awaiting a **human second annotator**:

- `annotation/double_annotation/natural_annotation_hasoc2021_annotator2.csv` (`20` rows, `0` annotated)
- `annotation/double_annotation/natural_annotation_hifox_annotator2.csv` (`20` rows, `0` annotated)
- `annotation/double_annotation/natural_annotation_indohatespeech_annotator2.csv` (`20` rows, `0` annotated)

Also queued for independent human review:
- Human spot-check/sign-off on `ai_review_2026-12-09` pre-annotations (especially the `7` `uncertain` detector rows, `8` false-positive detector rows, and `26` flagged natural-annotation rows).

### 5.2 Unstarted Primary Human Annotation Tasks (`1,927` rows)

| Task | File | Rows | Action Needed |
| :--- | :--- | ---: | :--- |
| PRISM label audit | `annotation/tasks/prism_label_audit_sample.csv` | 150 | Blind human `human_label` (`0`/`1`/`uncertain`) before inspecting `my_label`/`label_original` |
| Variant curation (HASOC) | `annotation/tasks/variant_candidates_v2_hasoc2021.csv` | 232 | Human `is_same_lemma`, `canonical_form`, `include_variant`, `confidence` |
| Variant curation (HiFoX) | `annotation/tasks/variant_candidates_v2_hifox.csv` | 478 | Human `is_same_lemma`, `canonical_form`, `include_variant`, `confidence` |
| Variant curation (Indo) | `annotation/tasks/variant_candidates_v2_indohatespeech.csv` | 527 | Human `is_same_lemma`, `canonical_form`, `include_variant`, `confidence` |
| Variant curation (PRISM) | `annotation/tasks/variant_candidates_v2_prism.csv` | 540 | Human `is_same_lemma`, `canonical_form`, `include_variant`, `confidence` |

---

## 6. Validation & Reproduction Commands

```powershell
.\.venv\Scripts\python.exe annotation/scripts/validate.py
.\.venv\Scripts\python.exe annotation/scripts/summarize.py --update-tracker
.\.venv\Scripts\python.exe -m unittest -v tests/test_annotation_workflow.py tests/test_new_datasets.py tests/test_noise_detect.py tests/test_noise_generate.py tests/test_eval_metrics.py
```
