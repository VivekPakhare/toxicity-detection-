# Task E Guideline: Spelling-Variant Candidate Curation

## Files
- `annotation/tasks/variant_candidates_v2_hasoc2021.csv` (`232` rows)
- `annotation/tasks/variant_candidates_v2_hifox.csv` (`478` rows)
- `annotation/tasks/variant_candidates_v2_indohatespeech.csv` (`527` rows)
- `annotation/tasks/variant_candidates_v2_prism.csv` (`540` rows)

## Columns
- **Read-only (do NOT modify):** `group_id`, `form`, `freq`, `share_in_group`, `edit_dist`, `source`
- **Human input:**
  - `is_same_lemma`: `yes`, `no`, or `uncertain` — Does `form` represent the same underlying lemma/word as the group's true anchor concept?
  - `canonical_form`: Standard canonical spelling (required whenever `include_variant` is `yes`; leave blank or note anchor if `no`).
  - `include_variant`: `yes`, `no`, or `uncertain` — Should `form` be included under `canonical_form` in the curated spelling-variant dictionary?
  - `confidence`: `high`, `medium`, or `low`
  - `annotator`: Your reviewer identifier.
  - `notes`: Free text explaining rejections or edge cases.

## Critical Linguistic Rules
**Do NOT assume words belong together just because they share consonants, small `edit_dist`, or the same `group_id`.** Explicitly reject or separate:
1. **Different grammatical forms / inflections** (e.g., `kar` vs `karo`/`kare`/`kara`; `hai` vs `hain`; `raha` vs `rahi`/`rahe` — distinct tense/gender/number forms, not noisy spelling!).
2. **Different words with similar spelling** (e.g., `the` vs `tha`/`thi`; `but` vs `baat`; `modi` vs `media`/`made`).
3. **Abbreviations** (`bc`, `mc`, `hv`, `kr` if used as SMS shorthand — judge carefully and document in `notes`).
4. **Transliteration differences** (`shree` vs `shri` vs `sri` — only include if normalizing to one canonical form is intended).
5. **Context-dependent meanings** (tokens that map to different Hindi/English words depending on context).

Do **not** modify `configs/spelling_variants.yaml` directly until curated `annotation/tasks/variant_candidates_v2_*.csv` sheets are validated and team-reviewed.
