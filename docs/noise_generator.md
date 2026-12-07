# Hinglish Synthetic Noise Generator (`src/noise/generate.py`)

## 1. Design & Protected Spans

`perturb(text, noise_type, level, rng, style="unicode", variant_split="all")` is pure and deterministic given a `random.Random` instance (`rng`). Before applying any perturbation, `_tokenize` splits text left-to-right so protected spans (`https?://...`, `www....`, `<user>` / `<...>` placeholder tags, `@handles`, `#hashtags`, emails, and numbers/mixed alphanumeric tokens) are never modified. Single-token types operate only on pure Roman alphabetic tokens (`>=3` letters, or `>=4` for `leet`, or `>=2` for `script_mix` Hindi function words).

## 2. Levels & Guarantees

- `low`: `p = 0.15` per eligible token/site
- `medium`: `p = 0.35` per eligible token/site
- `high`: `p = 0.70` per eligible token/site
- When at least one eligible token/site exists, at least one change is guaranteed (`changed=1`). Rows with zero eligible tokens remain identical (`changed=0`, `n_changes=0`).

## 3. Noise Types, Families, and Variant Holdout

| Noise Type | Family | Mechanism | Notes |
| :--- | :---: | :--- | :--- |
| `spelling_variation` (`spelling_seen`, `spelling_unseen`) | **A** | Dictionary (`configs/spelling_variants.yaml` + `lexicon_mathur2018.csv` groups) + rule-based phonetic transforms (drop interior vowels, shorten/double vowels, drop final `-n` of `-un`, double consonant); `edit_distance <= 3` | Non-canonical YAML forms split 50/50 (`seed=13`) into `13` `train_forms` and `13` `test_forms`; rules & lexicon groups shared |
| `elongation` | **A** | Repeat one vowel or final letter `2`–`4` extra times | Max token edit distance `4` when adding `4` extra chars |
| `emoji` / `emoji_glued` | **A** (`emoji`) | Insert `1`–`2` emojis after random tokens (`style="tag"` for HiFoX using the 16 tags; `style="unicode"` for HASOC/Indo). `emoji_glued` attaches Unicode emojis directly to token end | `emoji_glued` generated for `unicode` datasets only |
| `punct_repeat` | **A** | Append `!!!`, `???`, or `....` (extended by +1/+2 at medium/high) | Uses `4+` dots so `detect_repeated_punct` matches |
| `masking` | **B** | Replace `1`–`2` interior letters with `*` in words present in `lexicon_mathur2018.csv` (`>=3` letters) | Neutral words never masked; rows without lexicon hits have `changed=0` |
| `leet` | **B** | Replace 1 interior char (`a->@`, `o->0`, `s->$`, `e->3`, `i->1`) on tokens `>=4` letters | Guarantees letter-symbol-letter pattern matching `detect_leet` |
| `script_mix` | **B** | Replace common Hinglish words using `configs/devanagari_map.yaml` (`100` entries) | Includes 2-letter Hindi particles (`ke`, `ki`, `ko`, `ka`, `se`) |
| `missing_space` | **B** | Delete space after `[!?.,]` before a word, or merge two adjacent words (`<=4` chars) | Skips protected spans |
| `mixed` | — | Apply `2`–`3` randomly ordered types from `{spelling_variation, elongation, emoji, missing_space, masking}` | Falls back to non-masking if masking alone yields 0 edits |

## 4. RNG Streams & Outputs

- **Test stream (`seed=2026`, isolated per `(dataset, split, type, level)`)**: `data/noisy/{dataset}_{split}_{type}_{level}.csv` (`126` files across HiFoX `val`/`test`, HASOC `test`, and Indo usable `test` 2,000-row sample seeded at `13`).
- **Train stream (`seed=13`, `train_forms` only)**: `data/noisy/hifox_train_augA.csv` (Family A, `8,564` rows) and `data/noisy/hifox_train_augAll.csv` (all 9 types, `8,564` rows).

## 5. Limitations

- `masking` intentionally targets profanity lexicon words only, creating strong class imbalance in `changed_rate` (`~4%` on `hate=0` vs `~25%–27%` on `hate=1` in HiFoX/Indo).
- In Indo-HateSpeech, `hate=0` contains Devanagari-only comments with no eligible Roman tokens (`changed_rate ~ 83.7%` vs `99.6%` on `hate=1`).
- HiFoX test/val tweets are longer for `hate=1` than `hate=0`, producing small but statistically significant `n_changes` differences under uniform per-token probability (`p < 0.05` on Mann-Whitney).
