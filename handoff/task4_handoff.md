# Task 4 Handoff: Evaluation Harness & Classical Pilot

## 1. Contract & Manifest Summary

- **Contract (`docs/eval_contract.md`)**: `results/preds/{model}__{training}__{normalizer}__{seed}__{testset}.csv` with columns `id, prob_hate, pred, label` (`training` in `{clean, augA, augAll}`, `normalizer` in `{none, rule}`).
- **Manifest (`data/eval/testset_manifest.csv`)**: **`130`** testsets (`4` clean + `126` noisy): `hifox-val` (`1,836` rows: `1` clean + `30` noisy), `hifox-test` (`1,835` rows: `1` clean + `30` noisy), `hasoc2021-test` (`2,092` rows: `1` clean + `33` noisy), `indohatespeech-test` (`2,000` rows: `1` clean in `data/eval/indohatespeech_test_clean.csv` + `33` noisy).

## 2. Metrics List & Test Status

- **Metrics (`src/eval/metrics.py`)**: Per `(model, training, normalizer, seed, testset, subset)` across subsets `{all, changed, roman, roman_changed}`: `n`, `macro_f1`, `clean_macro_f1`, `f1_hate`, `precision_hate`, `recall_hate`, `accuracy`, `drop_abs`, `drop_rel`, paired bootstrap 95% CI (`B=1000`, `seed=2026`), `flip_rate`, `flip_hate_to_non`, `flip_non_to_hate`, `pred_hate_rate_shift_true1`, `pred_hate_rate_shift_true0`, `mcnemar_b`, `mcnemar_c`, `mcnemar_exact_p`, `mcnemar_chi2_p`, `recovery` (`NaN` if clean-vs-noisy base drop `< 0.01`).
- **Tests (`tests/test_eval_metrics.py`)**: **`5/5` passed** (hand-computed metrics, identical clean-vs-clean `drop=0`/`flip=0`, McNemar exact + chi2, recovery + `<0.01` NaN guard, bootstrap CI vs sklearn).
- **Eval runner (`src/eval/run.py`)**: Evaluated `780` prediction CSVs -> **`3,072`** rows in `metrics_long.csv` and `metrics_agg.csv` (`0` skipped files), plus `summary_tables.md` and `3` PNG charts in `results/eval/figures/`.

## 3. Pilot Clean Performance (Macro-F1, `normalizer=none`, `seed=13`, `C=1.0` tuned on HiFoX `val`)

| Model | Training | HiFoX Val (`all`, `1,836`) | HiFoX Test (`all`, `1,835`) | HASOC Test (`roman`, `470`) | HASOC Test (`all`, `2,092`) | Indo Test (`roman`, `885`) | Indo Test (`all`, `2,000`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidfword` | `clean` | 0.7609 | 0.7544 | 0.6296 | 0.5439 | 0.5573 | 0.6253 |
| `tfidfword` | `augA` | 0.7596 | 0.7564 | 0.6384 | 0.5525 | 0.5519 | 0.6281 |
| `tfidfword` | `augAll` | 0.7581 | 0.7553 | 0.6554 | 0.5602 | 0.5591 | 0.6315 |
| `tfidfchar` | `clean` | 0.7731 | 0.7650 | 0.5934 | 0.4803 | 0.6214 | 0.6758 |
| `tfidfchar` | `augA` | 0.7703 | 0.7631 | 0.6033 | 0.4982 | 0.6234 | 0.6824 |
| `tfidfchar` | `augAll` | 0.7749 | **0.7689** | 0.6208 | 0.5106 | 0.6227 | 0.6799 |

## 4. Key Degradation & Augmentation Results (Provisional)

> **Provisional**: variant groups are not yet curated, and synthetic perturbations (`74%–100%` of texts changed) are much stronger than natural noise rates.

- **HiFoX Test (`clean` training, `high` level, 95% bootstrap CI; `masking` on `changed` `n=260`)**:
  - `tfidfword` drops heavily on token-breaking noise: `mixed` **`+0.1215`** `[0.098, 0.146]` (flip `27.1%`), `missing_space` **`+0.1134`** `[0.092, 0.135]` (`25.6%`), `spelling_unseen` **`+0.0844`** `[0.064, 0.105]` (`22.5%`), `leet` **`+0.0678`** `[0.047, 0.087]` (`18.5%`), `spelling_seen` **`+0.0662`** `[0.045, 0.086]` (`18.7%`), `elongation` **`+0.0618`** `[0.041, 0.082]` (`19.0%`), `masking` `+0.0398` `[-0.002, 0.075]` (`6.5%`), `punct_repeat` `0.0000`.
  - `tfidfchar` is far more resilient: `spelling_unseen` `+0.0348` `[0.018, 0.053]` (`14.1%`), `mixed` `+0.0326` `[0.018, 0.048]` (`11.4%`), `spelling_seen` `+0.0289` `[0.014, 0.045]` (`12.4%`), `leet` `+0.0179` `[0.002, 0.032]`, `missing_space` `+0.0156` `[0.003, 0.029]`, `elongation` `+0.0079` `[-0.004, 0.020]`.
- **Augmentation (`augA` vs `augAll` on `tfidfword` HiFoX test)**:
  - `augA` improves seen Family A (`spelling_seen` `high` drop `0.0662 -> 0.0426`, `recovery=0.386`; `elongation` `0.0618 -> 0.0489`, `recovery=0.242`), **does not** help held-out `leet` (`0.0678 -> 0.0716`, `recovery=-0.026`).
  - `augAll` improves held-out Family B (`leet` `medium` `0.0286 -> 0.0104`, `recovery=0.667`; `leet` `high` `0.0678 -> 0.0482`, `recovery=0.302`; `missing_space` `high` `0.1134 -> 0.0917`, `recovery=0.199`; `masking` `high` `0.0398 -> 0.0041`) and `spelling_unseen` (`0.0844 -> 0.0625`, `recovery=0.270`).
- **HASOC & Indo (`roman` / `roman_changed`, `medium`)**:
  - HASOC `roman`: `augAll` raises clean transfer (`tfidfword` `0.6296 -> 0.6554`, `tfidfchar` `0.5934 -> 0.6208`) and achieves strong `tfidfchar` recovery (`elongation` `1.224`, `leet` `1.106`, `missing_space` `0.909`, `script_mix` `1.668`); `masking` (`roman_changed`, `n=40`) drops `0.1354` `[0.028, 0.272]` on `clean` `tfidfword`.
  - Indo `roman`: `tfidfchar` drops `<=0.024` across non-masking types; `masking` (`roman_changed`, `n=97`) drops `0.1293` `[0.064, 0.202]` on `clean` `tfidfword` (`augA` reduces to `0.0363`).

## 5. Shortcut Check (`pred_hate_rate_shift`, HiFoX Test `clean` Training, `high`)

- **Evasion / false-negative drop**: `tfidfword` `missing_space` shifts true-hate predictions by **`-0.2469`** (`true0`: `-0.0224`); `mixed` shifts `true1` **`-0.2208`** (`true0`: `+0.0224`); `masking` (`changed`) shifts `true1` `-0.0701` (`true0`: `-0.0435`).
- **False-positive drift on non-hate**: `spelling_unseen` shifts true non-hate predictions up by **`+0.1584`** on `tfidfword` (`true1`: `+0.0025`) and **`+0.0923`** on `tfidfchar` (`true1`: `+0.0323`); `leet` shifts `true0` `+0.0700` on `tfidfword` (`true1`: `-0.0645`).

## 6. Problems & Deviations

1. **No `normalizer=rule` runs yet**: Task 4 trained `normalizer=none` only; `src/normalize/` will be evaluated against this manifest in the next phase.
2. **Skipped empty `changed` subsets on clean testsets**: `changed` and `roman_changed` have `0` rows on `*-clean` testsets and are omitted from `metrics_long.csv`.
3. **Training time**: `tfidfchar` (`char_wb` 2–5 grams) across 3 regimes + 780 file writes took ~6m on CPU.

## 7. Decisions to Confirm

1. Confirm keeping `min_df=2` (`tfidfword`) and `min_df=3` (`tfidfchar`) for classical baselines.
2. Confirm using `changed` (HiFoX) / `roman_changed` (HASOC, Indo) as the canonical evaluation subset for `masking`, while using `all` / `roman` for other noise types.

## 8. Blockers

- None for Task 4; neural/LLM runs (`requirements-train.txt`) and `normalizer=rule` remain for subsequent tasks.

## 9. Exact Commands to Reproduce

```powershell
python -m src.eval.manifest
python -m unittest -v tests/test_eval_metrics.py
python -m src.train.classical
python -m src.eval.run --preds results/preds --out results/eval
```
