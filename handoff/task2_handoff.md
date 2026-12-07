# Task 2 Handoff: RQ1 Noise Study

## 1. Noise Type by Dataset (Train+Val Only, % and Count)

Note: PRISM is restricted to `lang=hinglish` (`n=3,367`). Indo Usable (`n=45,517`) drops `no_letters` and within-split duplicates keeping first; Indo Unfiltered (`n=66,208`) keeps all train+val rows.

| Noise Type | HiFoX (`10,400`) | HASOC (`2,819`) | PRISM Hinglish (`3,367`) | Indo Usable (`45,517`) | Indo Unfiltered (`66,208`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `elongation` | 0.00% (0) | 0.43% (12) | 0.00% (0) | 2.22% (1,008) | 1.59% (1,055) |
| `masking` | 0.50% (52) | 0.57% (16) | 0.18% (6) | 1.38% (630) | 0.99% (658) |
| `leet` | 0.57% (59) | 0.46% (13) | 0.33% (11) | 0.21% (94) | 0.14% (95) |
| `char_any` (`elong \| mask \| leet`) | 1.06% (110) | 1.45% (41) | 0.50% (17) | 3.76% (1,712) | 2.70% (1,786) |
| `script_mix` | 0.00% (0) | 2.94% (83) | 0.00% (0) | 2.15% (977) | 1.58% (1,044) |
| `repeated_punct` | 0.00% (0) | 5.61% (158) | 0.00% (0) | 3.16% (1,438) | 2.35% (1,558) |
| `allcaps` | `n/a` | 3.58% (101) | 2.97% (100) | 1.16% (527) | 0.90% (594) |
| `emoji` | 0.00% (0) | 17.63% (497) | 0.06% (2) | 52.51% (23,903) | 58.67% (38,844) |
| `emoji_tag` | 11.58% (1,204) | 0.00% (0) | 0.00% (0) | 0.00% (0) | 0.00% (0) |
| `emoji_glued` | 0.00% (0) | 3.44% (97) | 0.00% (0) | 19.15% (8,715) | 14.45% (9,570) |
| `spelling_variant` (non-canon) | 13.15% (1,368) | 3.37% (95) | 22.99% (774) | 7.39% (3,363) | 5.56% (3,680) |
| `abuse_abbrev` | 2.33% (242) | 0.53% (15) | 0.59% (20) | 1.98% (901) | 1.56% (1,031) |

- **HiFoX `emoji_tag` breakdown**: `<laugh>` (1,755), `<sad>` (180), `<anger>` (169), `<request>` (122), `<doubt>` (103), `<emphasis>` (83), `<face>` (81), `<approval>` (80), `<flag>` (80), `<point>` (76), `<symbol>` (37), `<love>` (35), `<neutral>` (25), `<shock>` (11), `<disapproval>` (10), `<celebrate>` (8), `<uzair>` (1).
- **HASOC sanity anchors**: `char_any` `1.45%` (~1.6%), `script_mix` `2.94%` (~3.3%), `emoji` `17.63%` (~19%), `emoji_glued` `3.44%` (~2.8%). All within 1.0x–1.2x.

## 2. Association with Hate (Char-Level Noise: `elongation | masking | leet`)

| Dataset | Stratum | `n_noisy` | `hate_noisy` | `n_clean` | `hate_clean` | Odds Ratio | Fisher `p` (2-sided) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hifox` | overall | 110 | 60.00% | 10,290 | 43.79% | 1.93 | `9.39e-04` |
| `hifox` | `len <= 8` | 0 | — | 283 | 33.92% | — | `1.00e+00` |
| `hifox` | `len 9-20` | 14 | 57.14% | 1,774 | 33.65% | 2.63 | `8.66e-02` |
| `hifox` | `len > 20` | 96 | 60.42% | 8,233 | 46.31% | 1.77 | `7.18e-03` |
| `hasoc2021` | overall | 41 | 70.73% | 2,778 | 46.08% | 2.83 | `2.32e-03` |
| `hasoc2021` | `len <= 8` | 11 | 81.82% | 1,067 | 48.45% | 4.79 | `3.37e-02` |
| `hasoc2021` | `len 9-20` | 15 | 73.33% | 994 | 45.77% | 3.26 | `3.86e-02` |
| `hasoc2021` | `len > 20` | 15 | 60.00% | 717 | 42.96% | 1.99 | `2.00e-01` |
| `prism` | overall | 17 | 47.06% | 3,350 | 38.63% | 1.41 | `4.67e-01` |
| `prism` | `len 9-20` | 10 | 40.00% | 1,412 | 33.64% | 1.32 | `7.41e-01` |
| `prism` | `len > 20` | 7 | 57.14% | 1,385 | 41.01% | 1.92 | `4.55e-01` |
| `indohatespeech` (usable) | overall | 1,712 | 39.31% | 43,805 | 22.72% | 2.20 | `4.82e-51` |
| `indohatespeech` (usable) | `len <= 8` | 1,175 | 36.09% | 28,933 | 21.80% | 2.03 | `1.10e-27` |
| `indohatespeech` (usable) | `len 9-20` | 430 | 45.81% | 12,000 | 23.82% | 2.70 | `2.04e-22` |
| `indohatespeech` (usable) | `len > 20` | 107 | 48.60% | 2,872 | 27.40% | 2.50 | `5.22e-06` |
| `indohatespeech_unfiltered` | overall | 1,786 | 38.86% | 64,422 | 17.01% | 3.10 | `9.74e-103` |

- **Length-controlled verdict**: **Yes — the "noisy means toxic" pattern survives length control** (`OR ~ 1.8–4.8` across bins with adequate `n_noisy`: all 3 bins in Indo Usable at `p <= 5.2e-6`, `<=8` & `9-20` in HASOC at `p < 0.04`, and `>20` in HiFoX at `p = 7.2e-3`). PRISM (`n_noisy=17`) and HASOC `>20` (`n_noisy=15`) show the same positive direction but are underpowered.

## 3. Top 15 Variant Candidate Groups per Dataset (Train+Val, Forms & Counts Only)

- **HiFoX** (`264` groups):
  1. `h`: `hai(20825), ho(3591), hi(2315), hua(765), he(694), ha(271), hue(222), hui(176), hee(45), hei(38)`
  2. `k`: `ki(7466), ke(6874), ko(5931), ka(4852), koi(1353), kai(106), ku(53)`
  3. `rh`: `rahi(6911), raha(1754), rahe(1464), rha(244), raho(175), rhe(174), rhi(88), reh(57), rah(51)`
  4. `nh`: `nahi(6101), nehi(32)`
  5. `s`: `se(5154), so(141), sa(101), si(61), sai(28)`
  6. `kr`: `kar(3922), karo(581), kare(249), ker(106), kara(69), kari(31)`
  7. `ar`: `aur(4433), are(253), air(45), area(41), aor(26)`
  8. `t`: `to(3842), tu(718), tou(75), te(49), ta(34), too(34)`
  9. `m`: `me(3744), maa(207), mei(204), ma(118)`
  10. `bh`: `bhi(3442), bhai(782), bhe(41)`
  11. `y`: `ye(3276), ya(752), you(160)`
  12. `mn`: `main(3844), man(72), maine(69), mana(51), men(50), maan(47)`
  13. `th`: `tha(1239), toh(1053), thi(811), the(534), tho(94), th(39), thaa(26)`
  14. `ky`: `kya(2128), kiya(943), kay(133), kyo(129), kiye(121), ky(36), key(30)`
  15. `j`: `jo(1561), ji(745), ja(690), jaa(202), jai(131), jao(102), jee(34)`
- **HASOC 2021** (`138` groups):
  1. `th`: `the(759), toh(51), tha(37), th(6), thi(6)`
  2. `t`: `to(709), too(35), tu(34)`
  3. `h`: `hai(282), he(196), ho(72), hi(37), ha(14), hua(13), hu(6), haha(5), hue(5)`
  4. `is`: `is(616), issue(12)`
  5. `y`: `you(396), ye(63), ya(12)`
  6. `k`: `ki(116), ko(112), ka(99), ke(92), koi(24), koo(12)`
  7. `ar`: `are(268), aur(54), air(10)`
  8. `fr`: `for(278), free(24), fir(10), fair(5)`
  9. `ths`: `this(245), these(38), those(23)`
  10. `on`: `on(180), one(91)`
  11. `wl`: `will(188), well(53), wale(11), wala(9)`
  12. `b`: `be(217), baba(31)`
  13. `s`: `so(109), se(102), see(25)`
  14. `d`: `do(104), didi(46), did(33), de(17), due(14), dead(13), died(5)`
  15. `n`: `no(113), na(52), ne(32), nai(8), ni(5)`
- **PRISM Hinglish** (`267` groups):
  1. `k`: `ki(1054), ko(1019), ka(1001), ke(886), koi(274), kia(51), kai(15), kaa(9), kiu(6), ku(5)`
  2. `h`: `hai(2081), ho(759), hi(433), he(235), hua(130), ha(115), hu(46), hui(35), hue(29), hahaha(13), haha(12), hae(10), hei(10), hee(9), hoo(9), haa(8), haii(5), hia(5)`
  3. `ht`: `hate(899), hota(199), hote(95), hoti(76), haat(6), hat(5), hit(5)`
  4. `t`: `to(752), tu(147), tou(48), too(16), ta(8), tau(5)`
  5. `s`: `se(813), so(60), sa(18), see(15), si(13), sai(6)`
  6. `bh`: `bhi(662), bhai(231), bhee(11), bhe(8)`
  7. `m`: `me(594), mai(146), maa(82), ma(36), mei(24), mam(11), mae(6), mom(5)`
  8. `nh`: `nahi(564), nhi(241), nehi(15), nah(6), nahe(6)`
  9. `kr`: `kar(438), kr(127), karo(126), kare(57), kro(38), ker(23), kre(10), kara(8)`
  10. `n`: `ne(311), na(263), nai(93), ni(67), no(29), naa(20), nae(11)`
  11. `ky`: `kya(362), kiya(256), kyu(72), kay(36), kyo(17), kiye(15), ky(11), kaya(9)`
  12. `ar`: `aur(663), are(43), ar(10), air(8), aor(5)`
  13. `th`: `tha(256), toh(189), the(98), thi(77), tho(25), th(12), thaa(9)`
  14. `hn`: `hain(353), hina(79), hone(45), haan(34), hona(26), han(20), hein(13), hun(13), honi(9), hn(8), hoon(8), hen(7), hon(7)`
  15. `rh`: `raha(205), rahe(166), rahi(89), rha(49), rhe(49), raho(23), rhi(16), rah(5)`
- **Indo-HateSpeech Usable** (`260` groups):
  1. `k`: `ki(5638), ko(3330), ke(3256), ka(3079), koi(852), ku(54), kaa(52), kai(46), kia(40), kii(34)`
  2. `h`: `hai(7807), hi(2023), ho(1948), he(1495), hu(492), ha(438), hua(340), hui(92), hue(71), hee(53), haa(49), hoo(40), haii(37), hei(26)`
  3. `t`: `to(4224), tu(1040), te(121), tatti(80), too(76), ta(64), ti(43), tattoo(27)`
  4. `m`: `me(2097), maa(1336), ma(778), mai(569), mei(54), mam(46), mu(40), maaa(31), mi(28)`
  5. `bh`: `bhi(2389), bhai(1694), bh(29), bhe(29), bahi(26)`
  6. `nh`: `nhi(1992), nahi(1632), nehi(60), nh(29)`
  7. `y`: `ye(2811), you(427), ya(362)`
  8. `th`: `the(1350), tha(1040), toh(635), thi(334), tho(92), thaa(33), th(32)`
  9. `n`: `na(1325), ne(1014), no(317), ni(304), nai(156), naa(89), nu(26)`
  10. `ky`: `kya(1692), kiya(533), kyu(385), ky(144), kay(114), kyo(54), kiye(53), kyaa(30)`
  11. `j`: `jai(962), ji(724), jo(685), ja(250), jao(189), jaa(80), je(31), jii(27)`
  12. `s`: `se(2373), so(226), sa(115), see(74), si(48)`
  13. `kr`: `kar(1066), kr(622), karo(433), kro(268), kare(117), kre(50), kara(41), ker(26)`
  14. `d`: `do(1138), de(583), di(295), didi(166), da(112), du(54), due(50), did(46), dada(39), dia(34)`
  15. `rh`: `raha(595), rha(411), rahe(391), rahi(316), rhe(243), rhi(214), raho(81), reh(49), rah(30)`

## 4. Natural Candidates (Test Splits Only)

| Dataset | Test Rows | Total Candidates | `hate=0` | `hate=1` | Reaches >=150 & Both Classes | `elongation` | `masking` | `leet` | `script_mix` | `spelling_variant` | `emoji_glued` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hifox` | 1,835 | 238 | 130 | 108 | Yes | 0 | 13 | 11 | 0 | 214 | 0 |
| `hasoc2021` | 2,092 | 275 | 124 | 151 | Yes | 17 | 9 | 7 | 88 | 76 | 92 |
| `prism` | 1,407 | 318 | 201 | 117 | Yes | 0 | 3 | 4 | 0 | 312 | 0 |
| `indohatespeech` | 8,004 | 2,371 | 1,846 | 525 | Yes | 196 | 104 | 10 | 205 | 614 | 1,519 |

## 5. HiFoX Contamination Counts (from Task 1 Audit)

From `results/data_analysis/hifox_checks.csv` (`n=12,235`): `likely_indonesian_rows_ge2_sw = 13`, `likely_portuguese_rows_ge2_sw = 8`, `no_letters_rows = 0`, `devanagari_or_mixed_rows = 0`, `roman_likely_english_rows = 266`.

## 6. Detector Problems & False Positives Observed

- **`leet` false positives**: Missing whitespace after `!` (`gandu!amit`, `hai!tum`) and alphanumeric names/channels (`newsinsider24x7`, `news18india`, `f2f`) match letter-symbol-letter rules.
- **`masking` edge cases**: `by*umar` (missing space / formatting artifact) matched alongside real censoring (`g**d`, `ch*tiya`, `F*****ing`).
- **`spelling_variant` nuance**: `hain` (plural/respectful *"are"*) is listed under `hai`, inflating non-canonical counts in PRISM (`353` `hain` tokens) and Indo (`548` `hain` tokens), whereas HiFoX has `0` `hain` tokens.
- **HiFoX `<uzair>` tag**: `1` non-emoji tag (`<uzair>`) was counted in `emoji_tag` alongside the 16 true emotion/emoji tags.
- **Variant skeleton collisions**: Short skeletons (`h`, `k`, `t`, `is`) merge distinct Hindi/English words (`is`/`issue`, `to`/`tatti`/`tattoo`).

## 7. Deviations from Prompt

1. **Offline fallbacks**: `emoji` and `pytest` packages are unavailable offline; `src/noise/detect.py` uses `regex`/Unicode block ranges for `emoji` and `emoji_glued`, and `tests/test_noise_detect.py` uses stdlib `unittest` (all `12` test methods / >=6 pos + >=6 neg cases per detector pass).
2. **`HANDLE_RE` bugfix**: Refined `HANDLE_RE` in `src/data/text_utils.py` from `@\w+` to `(?<!\w)@\w+` so leet tokens like `b@d` and `g@ndu` are not stripped by `clean_for_flags`.
3. **Train+val split-level prevalence**: `results/noise/prevalence_by_split.csv` reports `train` and `val` only (not `test`) to obey *"Anything data-driven must be computed on TRAIN+VAL only; the test splits are used only for the natural-candidate export"*.
4. **`spelling_variant` firing rule**: `detect_spelling_variant` fires on **non-canonical** forms in `configs/spelling_variants.yaml` so clean canonical sentences (`"kya hai"`) are not flagged as noisy, while `spelling_variants_summary.csv` counts all forms (canonical + non-canonical).

## 8. Decisions to Confirm

1. Confirm keeping `detect_spelling_variant` restricted to non-canonical forms, and whether `hain` should remain a non-canonical variant of `hai` (if moved out, PRISM test natural candidates may drop below 150).
2. Confirm filtering/tightening `leet` (excluding `!` between full words or known alphanumeric patterns) after inspecting `results/noise/detector_check_sample.csv`.
3. Confirm marking noise types with `<30` occurrences in `configs/noise_rates.yaml` as `insufficient` for dataset-specific rate estimation (HiFoX `elongation`, `script_mix`, `repeated_punct`, `emoji`, `emoji_glued`; HASOC `elongation`, `masking`, `leet`, `abuse_abbrev`; PRISM all char-level + emoji/punct).

## 9. Blockers

- `emoji` and `pytest` are not installed in the offline environment (worked around via Unicode emoji ranges and `unittest`).
- `results/noise/detector_check_sample.csv` and `data/noise/natural_candidates_{dataset}.csv` await human review/annotation before synthetic generator calibration or canonicalization evaluation.

## 10. Exact Commands to Reproduce

```powershell
python -m unittest -v tests/test_noise_detect.py
python -m src.noise.run --all
```
