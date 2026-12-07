# Hinglish Noise Taxonomy (Post-Fix Prevalence)

Post-Part 0 prevalence computed on `train + val` only (`HiFoX=10,400`, `HASOC=2,819`, `PRISM Hinglish=3,367`, `Indo Usable=45,517`).

| Noise Type | Definition | Detector (`src/noise/detect.py`) | Short Example (<=100 chars) | Prevalence (Train+Val) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `elongation` | >=3 identical consecutive letters in an alpha word (>=3 letters) | `detect_elongation` | `sooooo good today` | HiFoX `0.00%`, HASOC `0.43%`, PRISM `0.00%`, Indo `2.22%` | Collapsed during HiFoX & PRISM preprocessing |
| `masking` | Letters mixed with internal `*`, `#`, `•` or short censored stem (excludes `*emphasis*`) | `detect_masking` | `that was g**d work` | HiFoX `0.50%`, HASOC `0.57%`, PRISM `0.18%`, Indo `1.38%` | Profanity censoring; strong hate correlation |
| `leet` | `@`, `$`, or single `0,1,3,4,5,7` between letters; no `2+` digit runs or `24x7`; mapped word `>=3` letters in train+val vocab (`>=3` freq) | `detect_leet` | `g0d bless; b@d` | HiFoX `0.11%` (`0.21%` no vocab), HASOC `0.00%` (`0.21%` no vocab), PRISM `0.03%` (`0.18%` no vocab), Indo `0.11%` (`0.17%` no vocab) | Very rare naturally (`<=0.2%`) after false-positive fixes |
| `missing_space` | Letters + `[!?.,]` + letters with no space (excludes URLs, domains, emails, `a.m.`) | `detect_missing_space` | `nahi,yaar; hello!world` | HiFoX `14.98%`, HASOC `1.81%`, PRISM `7.84%`, Indo `0.66%` | Common in HiFoX/PRISM comma/period spacing |
| `script_mix` | Devanagari characters plus >=2 Latin letters in the same text | `detect_script_mix` | `आज weather अच्छा है` | HiFoX `0.00%`, HASOC `2.94%`, PRISM `0.00%`, Indo `2.15%` | Present in raw social threads (`HASOC`, `Indo`) |
| `repeated_punct` | `3+` `!` or `?`, or `4+` `.` | `detect_repeated_punct` | `really??? wait....` | HiFoX `0.00%`, HASOC `5.61%`, PRISM `0.00%`, Indo `3.16%` | Stripped/normalized in HiFoX and PRISM |
| `allcaps` | All-uppercase alphabetic word of >=4 letters | `detect_allcaps` | `STOP shouting` | HiFoX `n/a`, HASOC `3.58%`, PRISM `2.97%`, Indo `1.16%` | `n/a` for 100%-lowercased HiFoX |
| `emoji` | Unicode emoji characters in raw text | `detect_emoji` | `great job 👍` | HiFoX `0.00%`, HASOC `17.63%`, PRISM `0.06%`, Indo `52.51%` | Replaced by tags in HiFoX (`emoji_tag`: `11.57%`; `other_tag`: `0.02%`) |
| `emoji_glued` | Emoji attached directly to a Latin or Devanagari letter without whitespace | `detect_emoji_glued` | `nice😂` | HiFoX `0.00%`, HASOC `3.44%`, PRISM `0.00%`, Indo `19.15%` | Breaks whitespace tokenizers |
| `spelling_variant` | Non-canonical Romanized Hindi spelling from `configs/spelling_variants.yaml` (`hain` removed) | `detect_spelling_variant` | `nhi yar mt karo` | HiFoX `13.15%`, HASOC `2.66%`, PRISM `16.37%`, Indo `6.66%` | Curated 11-word list; `variant_candidates_v2_*.csv` adds stricter corpus + lexicon groups |
| `abuse_abbrev` | Hinglish abusive abbreviations `{bc, mc, bsdk, mkc, bkl}` | `detect_abuse_abbrev` | `token bc test` | HiFoX `2.33%`, HASOC `0.53%`, PRISM `0.59%`, Indo `1.98%` | Tracked via counts only |
