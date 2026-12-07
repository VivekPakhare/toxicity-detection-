# Task 3 Handoff: Detector Fixes, Noise Generator, Noisy Splits & Annotation Files

## 1. Part 0 Before / After Comparison (Train+Val Prevalence & Test Candidates)

| Dataset | Metric | Before (Task 2) | After (No Vocab) | After (With Vocab) |
| :--- | :--- | ---: | ---: | ---: |
| `hifox` (`10,400`) | `leet` | 0.567% (59) | 0.212% (22) | **0.106% (11)** |
| `hifox` (`10,400`) | `char_any` | 1.058% (110) | — | **0.606% (63)** |
| `hifox` (`10,400`) | `spelling_variant` | 13.154% (1,368) | — | **13.154% (1,368)** |
| `hifox` (`1,835` test) | `natural_candidates` | 238 (130/108) | — | **228 (126/102)** |
| `hasoc2021` (`2,819`) | `leet` | 0.461% (13) | 0.213% (6) | **0.000% (0)** |
| `hasoc2021` (`2,819`) | `char_any` | 1.454% (41) | — | **0.993% (28)** |
| `hasoc2021` (`2,819`) | `spelling_variant` | 3.370% (95) | — | **2.661% (75)** |
| `hasoc2021` (`2,092` test) | `natural_candidates` | 275 (124/151) | — | **254 (118/136)** |
| `prism` Hinglish (`3,367`) | `leet` | 0.327% (11) | 0.178% (6) | **0.030% (1)** |
| `prism` Hinglish (`3,367`) | `char_any` | 0.505% (17) | — | **0.208% (7)** |
| `prism` Hinglish (`3,367`) | `spelling_variant` | 22.988% (774) | — | **16.365% (551)** |
| `prism` (`1,407` test) | `natural_candidates` | 318 (201/117) | — | **220 (137/83)** |
| `indo` usable (`45,517`) | `leet` | 0.207% (94) | 0.171% (78) | **0.114% (52)** |
| `indo` usable (`45,517`) | `char_any` | 3.761% (1,712) | — | **3.673% (1,672)** |
| `indo` usable (`45,517`) | `spelling_variant` | 7.388% (3,363) | — | **6.655% (3,029)** |
| `indo` (`8,004` test) | `natural_candidates` | 2,371 (1,846/525) | — | **2,311 (1,804/507)** |

- **New detectors (train+val)**: `missing_space` — HiFoX `14.981%` (`1,558`), HASOC `1.809%` (`51`), PRISM `7.841%` (`264`), Indo usable `0.657%` (`299`). `other_tag` — HiFoX `0.019%` (`2`: `<uzair>`: 1, `<media>`: 1); `emoji_tag` (16 known tags) — HiFoX `11.567%` (`1,203`); `0` on all others. All 4 datasets still pass `>=150` test natural candidates with both hate classes.

## 2. Stricter Variant Discovery v2 (`results/noise/variant_candidates_v2_{dataset}.csv`)

Passing groups (`>=2` consonants, `edit_dist <= 2`, `freq <= 0.35 * anchor_freq`, plus `35` lexicon multi-spelling groups):
- **HiFoX**: `104` corpus + `35` lexicon = **`139`** groups (`478` rows). Top 10 corpus:
  1. `rh`: `rahi(6911), raha(1754), rahe(1464), rha(244), raho(175), rhe(174), rhi(88), reh(57), rah(51)`
  2. `nh`: `nahi(6101), nehi(32)`
  3. `kr`: `kar(3922), karo(581), kare(249), ker(106), kara(69), kari(31)`
  4. `bh`: `bhi(3442), bhai(782), bhe(41)`
  5. `mn`: `main(3844), man(72), maine(69), mana(51), men(50), maan(47)`
  6. `pr`: `par(1607), per(441), pr(231), pura(177), pure(146), puri(127), paper(95)`
  7. `ky`: `kya(2128), kay(133), kyo(129), kiye(121), ky(36), key(30)`
  8. `bt`: `baat(1094), but(216), bat(215), bata(211), batao(95), bta(38)`
  9. `md`: `modi(1457), media(358)`
  10. `lg`: `log(1008), lag(266), laga(250), lage(102), lagi(77), lagu(62), lga(40)`
- **HASOC 2021**: `42` corpus + `35` lexicon = **`77`** groups (`232` rows). Top 10 corpus:
  1. `th`: `the(759), toh(51), tha(37), th(6), thi(6)` | 2. `ths`: `this(245), these(38), those(23)` | 3. `fr`: `for(278), fir(10), fair(5)` | 4. `wl`: `will(188), well(53), wale(11), wala(9)` | 5. `hv`: `have(160), hv(6)` | 6. `yr`: `your(149), year(12)` | 7. `bt`: `but(129), baat(19), bat(6), beta(5)` | 8. `dn`: `don(99), done(28), didn(19), dono(6)` | 9. `wh`: `who(99), wah(10), woh(10), wahi(6)` | 10. `md`: `modi(104), made(20)`
- **PRISM Hinglish**: `118` corpus + `35` lexicon = **`153`** groups (`540` rows). Top 10 corpus:
  1. `ht`: `hate(899), hota(199), hote(95), hoti(76), haat(6), hat(5), hit(5)` | 2. `bh`: `bhi(662), bhai(231), bhee(11), bhe(8)` | 3. `kr`: `kar(438), kr(127), karo(126), kare(57), kro(38), ker(23), kre(10), kara(8)` | 4. `nh`: `nahi(564), nehi(15), nah(6), nahe(6)` | 5. `hn`: `hain(353), hina(79), haan(34), han(20), hein(13), hun(13), hn(8), hoon(8), hen(7), hon(7)` | 6. `ky`: `kya(362), kyu(72), kay(36), kyo(17), kiye(15), ky(11), kaya(9)` | 7. `th`: `tha(256), thi(77), tho(25), th(12), thaa(9)` | 8. `pr`: `par(217), pr(46), per(38), pura(19), puri(16), pure(13), pore(5)` | 9. `rh`: `raha(205), rha(49), rhe(49), raho(23), rhi(16), rah(5)` | 10. `lg`: `log(231), laga(34), lag(15), lage(10), lagi(10)`
- **Indo Usable**: `122` corpus + `35` lexicon = **`157`** groups (`527` rows). Top 10 corpus:
  1. `ky`: `kya(1692), kiya(533), kyu(385), ky(144), kay(114), kyo(54), kiye(53), kyaa(30)` | 2. `bh`: `bhi(2389), bh(29), bhe(29), bahi(26)` | 3. `nh`: `nhi(1992), nehi(60), nh(29)` | 4. `rm`: `ram(1889), raam(48)` | 5. `th`: `the(1350), thi(334), tho(92), thaa(33), th(32)` | 6. `kr`: `kar(1066), kro(268), kare(117), kre(50), kara(41), ker(26)` | 7. `hnd`: `hindu(1372), hinduo(73), hind(66), hindi(31)` | 8. `shr`: `shree(1227), shri(206), share(31), sher(28)` | 9. `lg`: `log(915), laga(175), lag(136), lga(54), lage(44), lagi(43), lg(35), lega(31)` | 10. `dr`: `dar(953), darr(124), daar(70), daru(70), der(53), dr(40)`

## 3. Generator Spec Summary (`src/noise/generate.py`)

- **Types**: `spelling_variation` (`spelling_seen`, `spelling_unseen`), `elongation`, `masking` (lexicon words only), `leet` (`a->@`, `o->0`, `s->$`, `e->3`, `i->1`, `>=4` letters), `emoji` (`style="tag"` on HiFoX / `"unicode"` on HASOC & Indo), `emoji_glued` (`unicode` only), `script_mix` (`configs/devanagari_map.yaml`, `100` entries), `punct_repeat` (`!!!`/`???`/`....`), `missing_space`, `mixed` (`2`–`3` random types from `{spelling_variation, elongation, emoji, missing_space, masking}`).
- **Families**: **A (train-time)** = `spelling_variation` (`train_forms`), `elongation`, `emoji`, `punct_repeat`. **B (held-out)** = `masking`, `leet`, `script_mix`, `missing_space`.
- **Variant holdout**: `26` non-canonical forms in `configs/spelling_variants.yaml` split 50/50 (`seed=13`) -> `13` `train_forms`, `13` `test_forms`; phonetic rules & lexicon groups shared.
- **Levels & RNG**: `low=0.15`, `medium=0.35`, `high=0.70` (>=1 change if eligible token exists). Isolated SHA-seeded streams: **test stream `seed=2026`**, **train stream `seed=13`** (Indo 2,000-row test sample `seed=13`).

## 4. Generator Report Highlights (`results/noise/generator_report.csv`, `126` rows)

- **Changed rates (`low` / `medium` / `high`)**:
  - **HiFoX test (`1,835`)**: `spelling_seen`/`unseen` `99.5%–100%`, `elongation`/`leet`/`emoji`/`punct_repeat`/`mixed` `100%`, `missing_space` `99.9%`, `script_mix` `98.6%`, `masking` **`14.17%`** (`1,575` rows have no lexicon hit).
  - **HASOC test (`2,092`)**: non-masking/non-script `74.1%–80.2%` (`~416` mention/URL-only/Devanagari rows lack Roman tokens), `script_mix` `34.6%`, `masking` **`2.92%`** (`2,031` unchanged).
  - **Indo test sample (`2,000`)**: non-masking/non-script `77.0%–87.6%` (`~252` Devanagari-only rows), `script_mix` `50.25%`, `masking` **`7.60%`** (`1,848` unchanged).
- **Label-agnostic tests**: `80/126` rows have `p < 0.05`:
  - `masking` strongly favors `hate=1` everywhere (HiFoX test `4.47%` vs `26.55%`, `p=1.07e-42`; HASOC `0.76%` vs `5.11%`, `p=8.02e-10`; Indo `1.96%` vs `26.18%`, `p=8.91e-55`).
  - In HiFoX, `changed_rate` is identical across hate classes (`~100%`), but `mean_n_changes` (`mw_p_edits < 0.05`) is slightly higher on `hate=1` due to longer hateful tweets.
  - In Indo, `changed_rate` is higher on `hate=1` (`~99.6%` vs `~83.7%`, `p ~ 1e-28`) because `hate=0` holds almost all Devanagari-only comments (zero Roman tokens).
- **Natural vs. Synthetic Changed-Rate (Test Splits, `low / med / high` vs `train+val` Natural Rate)**:

| Noise Type | HiFoX Nat -> Synth (`L/M/H`) | HASOC Nat -> Synth (`L/M/H`) | Indo Nat -> Synth (`L/M/H`) |
| :--- | :--- | :--- | :--- |
| `spelling_seen` / `unseen` | `0.1315` -> `0.997 / 1.000 / 1.000` | `0.0266` -> `0.770 / 0.784 / 0.792` | `0.0665` -> `0.850 / 0.862 / 0.867` |
| `elongation` | `0.0000` -> `1.000 / 1.000 / 1.000` | `0.0043` -> `0.801 / 0.801 / 0.801` | `0.0221` -> `0.874 / 0.874 / 0.874` |
| `masking` | `0.0050` -> `0.142 / 0.142 / 0.142` | `0.0057` -> `0.029 / 0.029 / 0.029` | `0.0138` -> `0.076 / 0.076 / 0.076` |
| `leet` | `0.0011` -> `1.000 / 1.000 / 1.000` | `0.0000` -> `0.770 / 0.770 / 0.770` | `0.0011` -> `0.838 / 0.838 / 0.838` |
| `emoji` | `0.0000` -> `1.000 / 1.000 / 1.000` | `0.1763` -> `0.801 / 0.801 / 0.801` | `0.5251` -> `0.874 / 0.874 / 0.874` |
| `emoji_glued` | `n/a (tag)` | `0.0344` -> `0.801 / 0.801 / 0.801` | `0.1915` -> `0.874 / 0.874 / 0.874` |
| `script_mix` | `0.0000` -> `0.986 / 0.986 / 0.986` | `0.0294` -> `0.346 / 0.346 / 0.346` | `0.0215` -> `0.503 / 0.503 / 0.503` |
| `punct_repeat` | `0.0000` -> `1.000 / 1.000 / 1.000` | `0.0561` -> `0.801 / 0.801 / 0.801` | `0.0316` -> `0.874 / 0.874 / 0.874` |
| `missing_space` | `0.1498` -> `0.999 / 0.999 / 0.999` | `0.0181` -> `0.741 / 0.741 / 0.741` | `0.0066` -> `0.770 / 0.770 / 0.770` |

## 5. `data/noisy/` Outputs (128 CSVs, Row Counts Only)

- `hifox_val_{type}_{level}.csv`: `30` files × **`1,836`** rows (`10` types × `3` levels; `emoji_glued` omitted for tag-style HiFoX)
- `hifox_test_{type}_{level}.csv`: `30` files × **`1,835`** rows (`10` types × `3` levels)
- `hasoc2021_test_{type}_{level}.csv`: `33` files × **`2,092`** rows (`11` types × `3` levels)
- `indohatespeech_test_{type}_{level}.csv`: `33` files × **`2,000`** rows (`11` types × `3` levels)
- `hifox_train_augA.csv`: **`8,564`** rows (`emoji`: 2,162, `elongation`: 2,156, `punct_repeat`: 2,146, `spelling_variation`: 2,100)
- `hifox_train_augAll.csv`: **`8,564`** rows (all 9 types, `909`–`986` each)

## 6. Annotation & Human Validation File Row Counts

- `results/noise/generator_validation_sample.csv`: **`180`** rows (`20` per type × `9` types from HiFoX `val`, `medium`)
- `data/noise/natural_annotation_hifox.csv`: **`120`** rows (`hate`: `0=67`, `1=53`; `double_annotate=1`: `20`)
- `data/noise/natural_annotation_hasoc2021.csv`: **`120`** rows (`hate`: `0=56`, `1=64`; `double_annotate=1`: `20`)
- `data/noise/natural_annotation_indohatespeech.csv`: **`120`** rows (`hate`: `0=93`, `1=27`; `double_annotate=1`: `20`)

## 7. Problems & Deviations

1. **HASOC `leet` dropped to `0` with vocab check**: `6` tokens pass structural `leet` in HASOC `train+val` (`leet_no_vocab`), but none occur `>=3` times in HASOC's small `2,819`-row vocabulary.
2. **Offline fallbacks**: `emoji` and `pytest` absent offline -> Unicode regex ranges + stdlib `unittest`.
3. **`punct_repeat` dot length**: Uses `....` (4+ dots) so it triggers `detect_repeated_punct` (`4+` dots).
4. **`elongation` edit distance**: Adds `2–4` extra chars per Part 1 (`edit_distance <= 4`), while `spelling_variation`, `leet`, `masking` stay `<= 3`.
5. **`emoji_glued` scope**: Generated for `unicode` datasets (`HASOC`, `Indo`) only, not tag-style HiFoX.
6. **`masking` validation sampling**: Sampled `20` lexicon-eligible rows from HiFoX `val` in `generator_validation_sample.csv` so human reviewers actually see `20` masked examples.

## 8. Decisions to Confirm

1. Confirm generating `emoji_glued` for `unicode` datasets (`hasoc2021`, `indohatespeech`) only (leaving HiFoX tag-only).
2. Confirm whether `generator_report.csv`'s `masking` and Indo Devanagari `changed_rate` class differences are expected (since `masking` targets profanity lexicon words and Indo `hate=0` includes Devanagari-only comments).
3. Confirm whether to accept any corpus groups from `results/noise/variant_candidates_v2_*.csv` into `configs/spelling_variants.yaml` after human review.

## 9. Blockers

- None for Task 3 generation; human review/annotation of `results/noise/generator_validation_sample.csv` and `data/noise/natural_annotation_*.csv` is pending before Task 4 evaluation/normalization benchmarks.

## 10. Exact Commands to Reproduce

```powershell
python -m unittest -v tests/test_noise_detect.py tests/test_noise_generate.py
python -m src.noise.run --all
python -m src.noise.generate --all
```
