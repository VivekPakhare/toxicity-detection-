# Classical Pilot Evaluation Report (`tfidfword`, `tfidfchar`)

> **Provisional Results Notice**: All numbers below are **provisional pilot results**. Variant candidate groups in `results/noise/variant_candidates_v2_*.csv` have not yet been human-curated into `configs/spelling_variants.yaml`, and our synthetic generator alters `74%–100%` of eligible test rows (`1–20` edits/text), which is **much stronger** than natural noise rates (`0.1%–16%`).

Trained on HiFoX `train` only (`seed=13`, `normalizer=none`, `C=1.0` chosen on HiFoX `val` clean macro-F1 from `[0.1, 1.0, 10.0]`): `clean` (`8,564` rows), `augA` (`+8,564` Family A), `augAll` (`+8,564` all types). Evaluated via `python -m src.eval.run --preds results/preds --out results/eval`.

## 1. Clean Macro-F1

| Model | Training | HiFoX Test (`all`, `1,835`) | HASOC Test (`roman`, `470`) | HASOC Test (`all`, `2,092`) | Indo Test (`roman`, `885`) | Indo Test (`all`, `2,000`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `tfidfword` | `clean` | 0.7544 | 0.6296 | 0.5439 | 0.5573 | 0.6253 |
| `tfidfword` | `augA` | 0.7564 | 0.6384 | 0.5525 | 0.5519 | 0.6281 |
| `tfidfword` | `augAll` | 0.7553 | 0.6554 | 0.5602 | 0.5591 | 0.6315 |
| `tfidfchar` | `clean` | 0.7650 | 0.5934 | 0.4803 | 0.6214 | 0.6758 |
| `tfidfchar` | `augA` | 0.7631 | 0.6033 | 0.4982 | 0.6234 | 0.6824 |
| `tfidfchar` | `augAll` | **0.7689** | 0.6208 | 0.5106 | 0.6227 | 0.6799 |

## 2. HiFoX Test Macro-F1 Drop (`clean` Training, 95% Paired Bootstrap CI)

Masking uses `changed` (`n=260`); all other noise types use `all` (`n=1,835`).

| Noise Type | `tfidfword` Low (95% CI) | `tfidfword` Med (95% CI) | `tfidfword` High (95% CI) | `tfidfchar` Low (95% CI) | `tfidfchar` Med (95% CI) | `tfidfchar` High (95% CI) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `spelling_seen` | +0.0076 `[-0.004, 0.019]` | +0.0158 `[-0.000, 0.032]` | **+0.0662** `[0.045, 0.086]` | +0.0079 `[-0.001, 0.016]` | +0.0047 `[-0.008, 0.017]` | **+0.0289** `[0.014, 0.045]` |
| `spelling_unseen` | +0.0092 `[-0.003, 0.021]` | **+0.0336** `[0.018, 0.049]` | **+0.0844** `[0.064, 0.105]` | +0.0098 `[-0.001, 0.021]` | +0.0052 `[-0.008, 0.018]` | **+0.0348** `[0.018, 0.053]` |
| `elongation` | **+0.0148** `[0.004, 0.026]` | **+0.0170** `[0.003, 0.032]` | **+0.0618** `[0.041, 0.082]` | +0.0020 `[-0.006, 0.009]` | +0.0011 `[-0.009, 0.011]` | +0.0079 `[-0.004, 0.020]` |
| `masking` (`changed`) | +0.0362 `[-0.003, 0.071]` | +0.0325 `[-0.006, 0.072]` | +0.0398 `[-0.002, 0.075]` | +0.0303 `[-0.001, 0.058]` | +0.0158 `[-0.028, 0.054]` | +0.0212 `[-0.017, 0.054]` |
| `leet` | +0.0089 `[-0.002, 0.020]` | **+0.0286** `[0.014, 0.043]` | **+0.0678** `[0.047, 0.087]` | -0.0019 `[-0.010, 0.007]` | +0.0049 `[-0.006, 0.016]` | **+0.0179** `[0.002, 0.032]` |
| `emoji` | +0.0057 `[-0.004, 0.016]` | **+0.0128** `[0.003, 0.023]` | -0.0057 `[-0.015, 0.004]` | +0.0113 `[-0.000, 0.023]` | **+0.0147** `[0.003, 0.027]` | +0.0010 `[-0.011, 0.013]` |
| `script_mix` | +0.0063 `[-0.002, 0.015]` | **+0.0127** `[0.001, 0.024]` | +0.0053 `[-0.008, 0.020]` | +0.0046 `[-0.001, 0.011]` | +0.0036 `[-0.004, 0.012]` | +0.0090 `[-0.001, 0.020]` |
| `punct_repeat` | +0.0000 `[0.000, 0.000]` | +0.0000 `[0.000, 0.000]` | +0.0000 `[0.000, 0.000]` | +0.0008 `[-0.003, 0.004]` | +0.0020 `[-0.002, 0.006]` | +0.0012 `[-0.003, 0.006]` |
| `missing_space` | +0.0139 `[-0.001, 0.028]` | **+0.0483** `[0.032, 0.065]` | **+0.1134** `[0.092, 0.135]` | +0.0063 `[-0.001, 0.014]` | +0.0061 `[-0.004, 0.016]` | **+0.0156** `[0.003, 0.029]` |
| `mixed` | **+0.0147** `[0.000, 0.029]` | **+0.0534** `[0.033, 0.071]` | **+0.1215** `[0.098, 0.146]` | **+0.0143** `[0.002, 0.026]` | **+0.0225** `[0.008, 0.036]` | **+0.0326** `[0.018, 0.048]` |

## 3. Flip Rates (`clean` Training, HiFoX Test)

- `tfidfword` flips up to `27.08%` (`mixed high`), `25.61%` (`missing_space high`), `22.51%` (`spelling_unseen high`), `18.96%` (`elongation high`), `18.53%` (`leet high`), `18.69%` (`spelling_seen high`), and `0.00%` (`punct_repeat`).
- `tfidfchar` cuts flips roughly in half: `14.11%` (`spelling_unseen high`), `12.43%` (`spelling_seen high`), `11.39%` (`mixed high`), `10.14%` (`leet high`), `7.08%` (`missing_space high`), `6.92%` (`elongation high`).

## 4. Shortcut Check (`pred_hate_rate_shift` by True Label, HiFoX Test `clean` Training)

Two distinct failure modes appear at `high` noise:
- **Toxicity-evasion bias (under-predicting hate)**: On `missing_space` (`tfidfword`: `true1` **`-0.2469`**, `true0` `-0.0224`; `tfidfchar`: `true1` `-0.0645`, `true0` `-0.0292`), `mixed` (`tfidfword`: `true1` **`-0.2208`**, `true0` `+0.0224`), and `masking` (`tfidfword`: `true1` `-0.0701`, `true0` `-0.0435`), breaking/masking toxic words causes true hate tweets to flip non-hate.
- **Spurious false-positive drift on non-hate**: On `spelling_unseen high` (`tfidfword`: `true0` **`+0.1584`**, `true1` `+0.0025`; `tfidfchar`: `true0` **`+0.0923`**, `true1` `+0.0323`) and `leet high` (`tfidfword`: `true0` `+0.0700`, `true1` `-0.0645`), OOV distortion pushes non-hate tweets toward positive predictions (`class_weight="balanced"` intercept effect).

## 5. Augmentation Effect on HiFoX Test (`augA` vs `augAll` vs `clean`)

- **Family A (`spelling_seen`, `elongation`, `emoji`, `punct_repeat`)**: At `high` noise on `tfidfword`, `augA` reduces `spelling_seen` drop from `0.0662` to `0.0426` (`recovery=0.386`) and `elongation` from `0.0618` to `0.0489` (`recovery=0.242`), comparable to `augAll`.
- **Held-out Family B (`masking`, `leet`, `script_mix`, `missing_space`)**: `augA` does **not** generalize to `leet` (`high` drop worsens slightly `0.0678 -> 0.0716`, `recovery=-0.026`), whereas `augAll` cuts `leet` drop to `0.0482` (`high`, `recovery=0.302`) and `0.0104` (`medium`, `recovery=0.667`), cuts `missing_space` (`0.1134 -> 0.0917`, `recovery=0.199`), and cuts `masking` (`0.0398 -> 0.0041`).
- **`spelling_seen` vs `spelling_unseen`**: Both `augA` and `augAll` improve `spelling_unseen` via shared phonetic rules (`tfidfword` `high` drop `0.0844 -> 0.0731` / `0.0625`), though `spelling_unseen` remains harder than `spelling_seen` (`0.0625` vs `0.0427` for `augAll`).

## 6. Cross-Domain HASOC & Indo (`roman` / `roman_changed` Subsets, `medium`)

- On **HASOC `roman` (`n=470`)**: `augAll` boosts clean transfer macro-F1 (`tfidfword` `0.6296 -> 0.6554`; `tfidfchar` `0.5934 -> 0.6208`) and recovers `tfidfchar` drops on `elongation` (`recovery=1.224`), `leet` (`1.106`), `missing_space` (`0.909`), and `script_mix` (`1.668`). On `masking` (`roman_changed`, `n=40`), `clean` `tfidfword` drops `0.1354` (`[0.028, 0.272]`) and `augA` reduces it to `0.0293`.
- On **Indo `roman` (`n=885`)**: `tfidfchar` is much stronger cleanly (`0.6214` vs `0.5573`) and loses `<=0.024` across all non-masking types; on `masking` (`roman_changed`, `n=97`), `clean` `tfidfword` drops `0.1293` (`[0.064, 0.202]`) and `augA` reduces it to `0.0363`.
