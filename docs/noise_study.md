# RQ1 Noise Study: Detectors, Prevalence, and Hate Association

All prevalence rates, variant discoveries, and hate-association tests below were computed strictly on **`train + val` splits** (seed `13`), using `src/noise/detect.py` and `src/noise/run.py`. Test splits were used exclusively to export `data/noise/natural_candidates_{dataset}.csv`.

## 1. Methods & Detector Definitions

- **Text inputs**: Character/lexical detectors (`elongation`, `masking`, `leet`, `script_mix`, `repeated_punct`, `allcaps`, `spelling_variant`, `abuse_abbrev`) run on cleaned copies produced by `src.data.text_utils.clean_for_flags` (removes URLs, handles matching `(?<!\w)@\w+`, `#hashtags`, `<...>` tokens). `emoji`, `emoji_tag`, and `emoji_glued` run on raw text.
- **Datasets (`train+val`)**:
  - `hifox` (`n=10,400`)
  - `hasoc2021` (`n=2,819`)
  - `prism` (`lang=hinglish` only, `n=3,367`)
  - `indohatespeech` usable (`n=45,517`: dropped `no_letters` and within-split duplicates keeping first) and `indohatespeech_unfiltered` (`n=66,208`)
- **Statistical tools**: Wilson 95% confidence intervals (`z=1.96`) in `results/noise/prevalence_*.csv` and `configs/noise_rates.yaml`; two-sided Fisher exact tests overall and stratified by `n_words` (`<=8`, `9-20`, `>20`) in `results/noise/hate_association.csv`.

## 2. Prevalence by Dataset (`train + val`, % and count)

| Noise Type | HiFoX (`10,400`) | HASOC (`2,819`) | PRISM Hinglish (`3,367`) | Indo Usable (`45,517`) | Indo Unfiltered (`66,208`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `elongation` | 0.00% (0) | 0.43% (12) | 0.00% (0) | 2.22% (1,008) | 1.59% (1,055) |
| `masking` | 0.50% (52) | 0.57% (16) | 0.18% (6) | 1.38% (630) | 0.99% (658) |
| `leet` | 0.57% (59) | 0.46% (13) | 0.33% (11) | 0.21% (94) | 0.14% (95) |
| `char_any` (`elong \| mask \| leet`) | 1.06% (110) | 1.45% (41) | 0.50% (17) | 3.76% (1,712) | 2.70% (1,786) |
| `script_mix` | 0.00% (0) | 2.94% (83) | 0.00% (0) | 2.15% (977) | 1.58% (1,044) |
| `repeated_punct` | 0.00% (0) | 5.61% (158) | 0.00% (0) | 3.16% (1,438) | 2.35% (1,558) |
| `allcaps` | `n/a` (lowercased) | 3.58% (101) | 2.97% (100) | 1.16% (527) | 0.90% (594) |
| `emoji` | 0.00% (0) | 17.63% (497) | 0.06% (2) | 52.51% (23,903) | 58.67% (38,844) |
| `emoji_tag` | 11.58% (1,204) | 0.00% (0) | 0.00% (0) | 0.00% (0) | 0.00% (0) |
| `emoji_glued` | 0.00% (0) | 3.44% (97) | 0.00% (0) | 19.15% (8,715) | 14.45% (9,570) |
| `spelling_variant` (non-canon) | 13.15% (1,368) | 3.37% (95) | 22.99% (774) | 7.39% (3,363) | 5.56% (3,680) |
| `abuse_abbrev` | 2.33% (242) | 0.53% (15) | 0.59% (20) | 1.98% (901) | 1.56% (1,031) |

- **HiFoX `emoji_tag` counts** (`results/noise/hifox_emoji_tags.csv`): `<laugh>` (1,755), `<sad>` (180), `<anger>` (169), `<request>` (122), `<doubt>` (103), `<emphasis>` (83), `<face>` (81), `<approval>` (80), `<flag>` (80), `<point>` (76), `<symbol>` (37), `<love>` (35), `<neutral>` (25), `<shock>` (11), `<disapproval>` (10), `<celebrate>` (8), `<uzair>` (1).
- **HASOC sanity anchors**: `char_any` `1.45%` (anchor `~1.6%`), `script_mix` `2.94%` (anchor `~3.3%`), `emoji` `17.63%` (anchor `~19%`), `emoji_glued` `3.44%` (anchor `~2.8%`).

## 3. Spelling Variant Highlights (`results/noise/spelling_variants_summary.csv`)

- **HiFoX**: `nahi` `6.35%` non-canonical (`nahi:6101; nahin:382; nehi:32`), `kyun` `100%` (`kyon:927`), `accha` `72.09%`, `hai` `0.18%` (`hai:20825; hei:38`; `hain:0`).
- **HASOC**: `nahi` `36.36%` (`nhi:36`), `kyun` `72.22%`, `accha` `87.50%`, `hai` `9.32%`.
- **PRISM Hinglish**: `nahi` `40.69%` (`nhi:241; nai:93`), `kyun` `67.13%`, `accha` `83.56%`, `hai` `15.20%` (`hain:353`).
- **Indo Usable**: `nahi` `60.40%` (`nhi:1992 > nahi:1632`), `kyun` `86.40%`, `accha` `71.50%`, `bahut` `46.11%`.

## 4. Association with Hate (`results/noise/hate_association.csv`)

- **Indo Usable**: `39.31%` vs `22.72%` (`OR=2.20`, `p=4.82e-51`) — **survives length control** in `<=8` (`36.09%` vs `21.80%`, `p=1.10e-27`), `9-20` (`45.81%` vs `23.82%`, `p=2.04e-22`), and `>20` (`48.60%` vs `27.40%`, `p=5.22e-06`).
- **HASOC 2021**: `70.73%` vs `46.08%` (`OR=2.83`, `p=2.32e-03`) — survives in `<=8` (`p=0.0337`) and `9-20` (`p=0.0386`); positive but underpowered in `>20` (`60.00%` vs `42.96%`, `p=0.1996`, `n=15`).
- **HiFoX**: `60.00%` vs `43.79%` (`OR=1.93`, `p=9.39e-04`) — survives in `>20` (`60.42%` vs `46.31%`, `p=7.18e-03`), positive trend in `9-20` (`p=0.0866`, `n=14`).
- **PRISM Hinglish**: `47.06%` vs `38.63%` (`OR=1.41`, `p=0.467`, underpowered `n_noisy=17`).

## 5. First Answer to RQ1

Real-world uncleaned Hinglish social text (`HASOC`, `Indo-HateSpeech`) is dominated by **spelling variation** (`3.4%–7.4%` on tracked non-canonical cues), **emojis** (`17.6%–52.5%`) including **glued emojis** (`3.4%–19.1%`), **repeated punctuation** (`3.2%–5.6%`), **all-caps shouting** (`1.2%–3.6%`), and **script mixing** (`2.1%–2.9%`), with **character-level perturbations** (`1.5%–3.8%` across elongation, masking, and leet) strongly correlated with toxicity even after controlling for comment length. By contrast, benchmark datasets that apply aggressive preprocessing (`HiFoX`, `PRISM`) strip out elongation (`0.0%`), emojis (`0.0%–0.1%`), repeated punctuation (`0.0%`), script mixing (`0.0%`), and—in HiFoX—casing (`allcaps: n/a`), hiding real-world surface noise unless reintroduced synthetically or evaluated on HASOC/natural test subsets.
