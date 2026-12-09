"""Run RQ1 noise prevalence, Fisher hate association, variant discovery, and human-check exports.

Run with:
    python -m src.noise.run --all
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys
from collections import Counter

import pandas as pd
import yaml
from scipy.stats import fisher_exact

from src.data.text_utils import clean_for_flags, edit_distance, normalize_for_dedup
from src.noise.detect import detect_all, detect_leet, load_spelling_variants
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
PROCESSED_DIR = ROOT / "data" / "processed"
LEXICON_CSV = PROCESSED_DIR / "lexicon_mathur2018.csv"
RESULTS_DIR = ROOT / "results" / "noise"
DATA_NOISE_DIR = ROOT / "data" / "noise"
NOISE_RATES_YAML = ROOT / "configs" / "noise_rates.yaml"

DETECTORS = [
    "elongation",
    "masking",
    "leet",
    "leet_no_vocab",
    "missing_space",
    "script_mix",
    "repeated_punct",
    "allcaps",
    "emoji",
    "emoji_tag",
    "other_tag",
    "emoji_glued",
    "spelling_variant",
    "abuse_abbrev",
]
TOKEN_DETECTORS = {"elongation", "masking", "leet", "allcaps", "spelling_variant", "abuse_abbrev"}
SAMPLE_DETECTORS = ["elongation", "masking", "leet", "missing_space", "script_mix", "emoji_glued", "spelling_variant"]
NATURAL_DETECTORS = ["elongation", "masking", "leet", "script_mix", "spelling_variant", "emoji_glued"]
ROMAN_TOK_RE = re.compile(r"[a-z]{2,}")
ALPHA_LOWER_RE = re.compile(r"[a-z]+")
Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Compute Wilson 95% confidence interval for proportion k/n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, round(center - half, 6)), min(1.0, round(center + half, 6))


def consonant_skeleton(token: str) -> str:
    """Lowercase, keep first char, drop subsequent vowels, and collapse repeated characters."""
    s = token.lower()
    if not s:
        return ""
    body = s[0] + re.sub(r"[aeiou]", "", s[1:])
    return re.sub(r"(.)\1+", r"\1", body)


def build_trainval_vocab(df: pd.DataFrame, min_freq: int = 3) -> set[str]:
    """Build alphabetic (>=3 letter) vocabulary occurring >= min_freq times in train+val."""
    counts: Counter[str] = Counter()
    for raw in df["text"]:
        cleaned = clean_for_flags(raw).lower()
        for tok in ALPHA_LOWER_RE.findall(cleaned):
            if len(tok) >= 3:
                counts[tok] += 1
    return {w for w, c in counts.items() if c >= min_freq}


def load_dataset_splits(ds: str, splits: list[str], usable_indo: bool = True) -> pd.DataFrame:
    """Load processed splits joined with flags; apply PRISM hinglish and Indo usable filters."""
    dfs = [
        pd.read_csv(PROCESSED_DIR / f"{ds}_{sp}.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False)
        for sp in splits
    ]
    df = pd.concat(dfs, ignore_index=True)
    flags = pd.read_csv(PROCESSED_DIR / f"{ds}_flags.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False)
    df = df.merge(flags, on=["id", "split"], how="inner", validate="one_to_one")

    if ds == "prism":
        df = df[df["lang"] == "hinglish"].copy()
    elif ds == "indohatespeech" and usable_indo:
        df = df[df["lang_flag"] != "no_letters"].copy()
        df["_norm"] = df["text"].map(normalize_for_dedup)
        keep_non_empty = ~df.duplicated(subset=["split", "_norm"], keep="first") | (df["_norm"] == "")
        df = df[keep_non_empty].drop(columns=["_norm"]).copy()
    return df.reset_index(drop=True)


def annotate_detectors(df: pd.DataFrame, leet_vocab: set[str] | None = None) -> pd.DataFrame:
    """Run all noise detectors once per row and store bool flags, spans, and token counts."""
    records: list[dict[str, object]] = []
    for raw in df["text"]:
        res = detect_all(raw, leet_vocab=leet_vocab)
        cleaned = clean_for_flags(raw)
        nv_fired, nv_spans = detect_leet(cleaned, vocab=None)
        res["leet_no_vocab"] = (nv_fired, nv_spans)

        rec: dict[str, object] = {}
        for name, (fired, spans) in res.items():
            rec[f"det_{name}"] = fired
            rec[f"cnt_{name}"] = len(spans)
            rec[f"spans_{name}"] = spans
        rec["det_char_any"] = res["elongation"][0] or res["masking"][0] or res["leet"][0]
        rec["cleaned_text"] = cleaned
        records.append(rec)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)


def _prevalence_rows(df: pd.DataFrame, ds_label: str, group_cols: list[str]) -> list[dict[str, object]]:
    """Compute detector prevalence rows with Wilson 95% CIs grouped by `group_cols`."""
    rows: list[dict[str, object]] = []
    det_list = DETECTORS + ["char_any"]
    groups = [("all", df)] if not group_cols else list(df.groupby(group_cols, sort=True))
    for gkey, sub in groups:
        n = len(sub)
        key_dict = {}
        if group_cols:
            vals = gkey if isinstance(gkey, tuple) else (gkey,)
            key_dict = dict(zip(group_cols, vals))
        for det in det_list:
            if det == "allcaps" and ds_label == "hifox":
                rows.append(
                    {
                        "dataset": ds_label,
                        **key_dict,
                        "detector": det,
                        "n_texts": n,
                        "count": "n/a",
                        "pct": "n/a",
                        "ci_low_pct": "n/a",
                        "ci_high_pct": "n/a",
                    }
                )
                continue
            k = int(sub[f"det_{det}"].sum())
            lo, hi = wilson_ci(k, n)
            rows.append(
                {
                    "dataset": ds_label,
                    **key_dict,
                    "detector": det,
                    "n_texts": n,
                    "count": k,
                    "pct": round(100.0 * k / n, 3) if n else 0.0,
                    "ci_low_pct": round(100.0 * lo, 3),
                    "ci_high_pct": round(100.0 * hi, 3),
                }
            )
    return rows


def compute_spelling_table(df: pd.DataFrame, ds_label: str) -> list[dict[str, object]]:
    """Count total tokens, forms seen, and % non-canonical per spelling-variant group."""
    canon_map, _ = load_spelling_variants()
    tok_counts: Counter[str] = Counter()
    for cleaned in df["cleaned_text"]:
        tok_counts.update(ALPHA_LOWER_RE.findall(cleaned.lower()))

    rows: list[dict[str, object]] = []
    for canon, forms in canon_map.items():
        seen = {f: tok_counts[f] for f in forms if tok_counts[f] > 0}
        total = sum(seen.values())
        non_canon = sum(cnt for f, cnt in seen.items() if f != canon)
        rows.append(
            {
                "dataset": ds_label,
                "canonical": canon,
                "total_tokens": total,
                "non_canonical_tokens": non_canon,
                "pct_non_canonical": round(100.0 * non_canon / total, 2) if total else 0.0,
                "forms_seen": "; ".join(f"{f}:{c}" for f, c in seen.items()),
            }
        )
    return rows


def _fisher_row(sub: pd.DataFrame, ds_label: str, stratum: str) -> dict[str, object]:
    """Compute hate rate with vs without char-level noise and two-sided Fisher exact test."""
    noisy = sub[sub["det_char_any"]]
    clean = sub[~sub["det_char_any"]]
    n_noisy, h_noisy = len(noisy), int((noisy["hate"] == 1).sum())
    n_clean, h_clean = len(clean), int((clean["hate"] == 1).sum())
    table = [[h_noisy, n_noisy - h_noisy], [h_clean, n_clean - h_clean]]
    odds_ratio, p_val = fisher_exact(table, alternative="two-sided") if (n_noisy > 0 and n_clean > 0) else (float("nan"), 1.0)
    return {
        "dataset": ds_label,
        "stratum": stratum,
        "n_noisy": n_noisy,
        "hate_noisy": h_noisy,
        "hate_rate_noisy": round(h_noisy / n_noisy, 4) if n_noisy else float("nan"),
        "n_clean": n_clean,
        "hate_clean": h_clean,
        "hate_rate_clean": round(h_clean / n_clean, 4) if n_clean else float("nan"),
        "odds_ratio": round(float(odds_ratio), 4) if not math.isnan(odds_ratio) else float("nan"),
        "fisher_p": float(f"{p_val:.4e}"),
    }


def compute_hate_association(df: pd.DataFrame, ds_label: str) -> list[dict[str, object]]:
    """Compute overall and length-binned Fisher exact hate-rate comparisons."""
    rows = [_fisher_row(df, ds_label, "overall")]
    nw = df["n_words"].astype(int)
    for label, mask in [("len_le_8", nw <= 8), ("len_9_20", (nw >= 9) & (nw <= 20)), ("len_gt_20", nw > 20)]:
        rows.append(_fisher_row(df[mask], ds_label, label))
    return rows


def discover_variants(df: pd.DataFrame, ds_label: str) -> pd.DataFrame:
    """Original v1 discovery: top 1,500 Roman >=2-letter tokens grouped by skeleton (>=2 forms, freq>=5)."""
    tok_counts: Counter[str] = Counter()
    for cleaned in df["cleaned_text"]:
        tok_counts.update(ROMAN_TOK_RE.findall(cleaned.lower()))

    groups: dict[str, list[tuple[str, int]]] = {}
    for form, freq in tok_counts.most_common(1500):
        if freq < 5:
            continue
        groups.setdefault(consonant_skeleton(form), []).append((form, freq))

    kept = [(skel, forms) for skel, forms in groups.items() if len(forms) >= 2]
    kept.sort(key=lambda item: sum(f[1] for f in item[1]), reverse=True)

    out_rows: list[dict[str, object]] = []
    for gid, (skel, forms) in enumerate(kept, start=1):
        tot = sum(f[1] for f in forms)
        for form, freq in sorted(forms, key=lambda x: (-x[1], x[0])):
            out_rows.append(
                {
                    "group_id": f"{ds_label}_{gid:04d}_{skel}",
                    "form": form,
                    "freq": freq,
                    "share_in_group": round(freq / tot, 4),
                }
            )
    return pd.DataFrame(out_rows)


def discover_variants_v2(df: pd.DataFrame, ds_label: str, lex_df: pd.DataFrame) -> pd.DataFrame:
    """Improved variant discovery: >=2-consonant skeleton, edit<=2, freq<=0.35*anchor, plus lexicon groups."""
    tok_counts: Counter[str] = Counter()
    for cleaned in df["cleaned_text"]:
        tok_counts.update(ROMAN_TOK_RE.findall(cleaned.lower()))

    groups: dict[str, list[tuple[str, int]]] = {}
    for form, freq in tok_counts.most_common(1500):
        if freq < 5:
            continue
        skel = consonant_skeleton(form)
        if sum(1 for c in skel if c not in "aeiou") < 2:
            continue
        groups.setdefault(skel, []).append((form, freq))

    kept_corpus: list[tuple[str, list[tuple[str, int, int]]]] = []
    for skel, forms in groups.items():
        if len(forms) < 2:
            continue
        forms_sorted = sorted(forms, key=lambda x: (-x[1], x[0]))
        anchor, anchor_freq = forms_sorted[0]
        filtered = [(anchor, anchor_freq, 0)]
        for form, freq in forms_sorted[1:]:
            dist = edit_distance(form, anchor)
            if dist <= 2 and freq <= 0.35 * anchor_freq:
                filtered.append((form, freq, dist))
        if len(filtered) >= 2:
            kept_corpus.append((skel, filtered))

    kept_corpus.sort(key=lambda item: sum(x[1] for x in item[1]), reverse=True)
    out_rows: list[dict[str, object]] = []
    for gid, (skel, forms) in enumerate(kept_corpus, start=1):
        tot = sum(x[1] for x in forms)
        for form, freq, dist in forms:
            out_rows.append(
                {
                    "group_id": f"{ds_label}_c_{gid:04d}_{skel}",
                    "form": form,
                    "freq": freq,
                    "share_in_group": round(freq / tot, 4) if tot else 0.0,
                    "edit_dist": dist,
                    "source": "corpus",
                }
            )

    # Merge multi-spelling profanity lexicon variant groups
    for vgid, grp in lex_df.groupby("variant_group_id", sort=True):
        forms = sorted({str(w).strip().lower() for w in grp["word"] if str(w).strip().isalpha()})
        if len(forms) < 2:
            continue
        form_freqs = sorted([(f, tok_counts[f]) for f in forms], key=lambda x: (-x[1], x[0]))
        anchor = form_freqs[0][0]
        tot = sum(x[1] for x in form_freqs)
        for form, freq in form_freqs:
            out_rows.append(
                {
                    "group_id": f"lex_{int(vgid):03d}",
                    "form": form,
                    "freq": freq,
                    "share_in_group": round(freq / tot, 4) if tot else 0.0,
                    "edit_dist": edit_distance(form, anchor),
                    "source": "lexicon",
                }
            )
    return pd.DataFrame(out_rows)


def build_noise_rates_yaml(datasets_tv: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Build configs/noise_rates.yaml payload from train+val statistics."""
    payload: dict[str, object] = {}
    yaml_detectors = [d for d in DETECTORS if d != "leet_no_vocab"]
    for ds_label, df in datasets_tv.items():
        n_texts = len(df)
        n_tokens = int(df["n_words"].astype(int).sum())
        ds_entry: dict[str, object] = {"n_texts": n_texts, "n_tokens": n_tokens, "detectors": {}}
        for det in yaml_detectors:
            if det == "allcaps" and ds_label == "hifox":
                ds_entry["detectors"][det] = {"status": "n/a (lowercased dataset)", "per_text": None, "per_token": None}
                continue
            k_text = int(df[f"det_{det}"].sum())
            lo, hi = wilson_ci(k_text, n_texts)
            entry: dict[str, object] = {
                "status": "insufficient" if k_text < 30 else "ok",
                "per_text": {
                    "count": k_text,
                    "total": n_texts,
                    "rate": round(k_text / n_texts, 6) if n_texts else 0.0,
                    "ci_95": [lo, hi],
                },
            }
            if det in TOKEN_DETECTORS:
                k_tok = int(df[f"cnt_{det}"].sum())
                t_lo, t_hi = wilson_ci(k_tok, n_tokens)
                entry["per_token"] = {
                    "count": k_tok,
                    "total": n_tokens,
                    "rate": round(k_tok / n_tokens, 6) if n_tokens else 0.0,
                    "ci_95": [t_lo, t_hi],
                }
            else:
                entry["per_token"] = None
            ds_entry["detectors"][det] = entry
        payload[ds_label] = ds_entry
    return payload


def export_detector_check_sample(
    datasets_tv: dict[str, pd.DataFrame],
    seed: int,
    datasets: list[str] | None = None,
) -> pd.DataFrame:
    """Sample 15 random flagged examples per detector per dataset."""
    rows: list[dict[str, object]] = []
    ds_list = datasets if datasets is not None else ["hifox", "hasoc2021", "indohatespeech"]
    for ds in ds_list:
        df = datasets_tv[ds]
        for det in SAMPLE_DETECTORS:
            flagged = df[df[f"det_{det}"]]
            if flagged.empty:
                continue
            take_n = min(15, len(flagged))
            sampled = flagged.sample(n=take_n, random_state=seed)
            for r in sampled.itertuples():
                spans = getattr(r, f"spans_{det}")
                rows.append(
                    {
                        "dataset": ds,
                        "id": r.id,
                        "detector": det,
                        "matched_span": "; ".join(spans[:5]),
                        "text": r.cleaned_text,
                        "my_verdict": "",
                        "notes": "",
                    }
                )
    return pd.DataFrame(rows)


def export_natural_candidates(
    vocabs: dict[str, set[str]],
    datasets: list[str] | None = None,
) -> pd.DataFrame:
    """Export TEST-split natural noise candidates per dataset and print class/detector counts."""
    DATA_NOISE_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    ds_list = datasets if datasets is not None else ["hifox", "hasoc2021", "prism", "indohatespeech"]
    for ds in ds_list:
        test_df = annotate_detectors(load_dataset_splits(ds, ["test"], usable_indo=True), leet_vocab=vocabs[ds])
        mask = pd.Series(False, index=test_df.index)
        for det in NATURAL_DETECTORS:
            mask = mask | test_df[f"det_{det}"]
        cand = test_df[mask].copy()

        fired_lists = [
            ",".join(d for d in NATURAL_DETECTORS if bool(cand.at[idx, f"det_{d}"]))
            for idx in cand.index
        ]
        out = pd.DataFrame(
            {
                "id": cand["id"].values,
                "dataset": ds,
                "split": cand["split"].values,
                "text": cand["text"].values,
                "detectors_fired": fired_lists,
                "hate": cand["hate"].values,
                "canonical_text": "",
            }
        )
        out.to_csv(DATA_NOISE_DIR / f"natural_candidates_{ds}.csv", index=False, encoding="utf-8")

        h0 = int((out["hate"] == 0).sum())
        h1 = int((out["hate"] == 1).sum())
        det_counts = {d: int(cand[f"det_{d}"].sum()) for d in NATURAL_DETECTORS}
        summary_rows.append(
            {
                "dataset": ds,
                "test_rows": len(test_df),
                "total_candidates": len(out),
                "hate_0": h0,
                "hate_1": h1,
                "reaches_150_both_classes": len(out) >= 150 and h0 > 0 and h1 > 0,
                **{f"det_{d}": det_counts[d] for d in NATURAL_DETECTORS},
            }
        )
    return pd.DataFrame(summary_rows)


def _run_new_datasets(seed: int, lex_df: pd.DataFrame, force: bool) -> None:
    """Run RQ1 noise prevalence, Fisher hate association, variants, and natural test candidates for THAR & Srivastava."""
    new_ds = ["thar", "srivastava"]
    targets = [
        RESULTS_DIR / "new_datasets_prevalence_overall.csv",
        RESULTS_DIR / "new_datasets_prevalence_by_split.csv",
        RESULTS_DIR / "new_datasets_prevalence_by_lang_flag.csv",
        RESULTS_DIR / "new_datasets_class_association.csv",
        RESULTS_DIR / "new_datasets_spelling_variants_summary.csv",
        RESULTS_DIR / "detector_check_sample_new_datasets.csv",
        RESULTS_DIR / "natural_candidates_summary_new_datasets.csv",
        *(RESULTS_DIR / f"variant_candidates_v2_{ds}.csv" for ds in new_ds),
        *(DATA_NOISE_DIR / f"natural_candidates_{ds}.csv" for ds in new_ds),
    ]
    existing = [p for p in targets if p.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Refusing to overwrite {len(existing)} existing new-dataset noise outputs (pass --force): "
            f"{existing[0].relative_to(ROOT).as_posix()} ..."
        )

    raw_tv = {ds: load_dataset_splits(ds, ["train", "val"], usable_indo=False) for ds in new_ds}
    vocabs = {ds: build_trainval_vocab(df, min_freq=3) for ds, df in raw_tv.items()}
    datasets_tv = {ds: annotate_detectors(df, leet_vocab=vocabs[ds]) for ds, df in raw_tv.items()}

    sriv_hing = datasets_tv["srivastava"]
    sriv_hing = sriv_hing[sriv_hing["dataset_lang_label"] == "hinglish"].copy()
    study_groups = {
        "thar": datasets_tv["thar"],
        "srivastava": datasets_tv["srivastava"],
        "srivastava_hinglish": sriv_hing,
    }

    prev_overall: list[dict[str, object]] = []
    prev_split: list[dict[str, object]] = []
    prev_lang: list[dict[str, object]] = []
    hate_rows: list[dict[str, object]] = []
    sp_rows: list[dict[str, object]] = []
    for label, df in study_groups.items():
        prev_overall.extend(_prevalence_rows(df, label, []))
        prev_split.extend(_prevalence_rows(df, label, ["split"]))
        prev_lang.extend(_prevalence_rows(df, label, ["lang_flag"]))
        hate_rows.extend(compute_hate_association(df, label))
        sp_rows.extend(compute_spelling_table(df, label))

    pd.DataFrame(prev_overall).to_csv(RESULTS_DIR / "new_datasets_prevalence_overall.csv", index=False, encoding="utf-8")
    pd.DataFrame(prev_split).to_csv(RESULTS_DIR / "new_datasets_prevalence_by_split.csv", index=False, encoding="utf-8")
    pd.DataFrame(prev_lang).to_csv(RESULTS_DIR / "new_datasets_prevalence_by_lang_flag.csv", index=False, encoding="utf-8")
    pd.DataFrame(hate_rows).to_csv(RESULTS_DIR / "new_datasets_class_association.csv", index=False, encoding="utf-8")
    pd.DataFrame(sp_rows).to_csv(RESULTS_DIR / "new_datasets_spelling_variants_summary.csv", index=False, encoding="utf-8")

    v2_summary: list[str] = []
    for ds in new_ds:
        v2_df = discover_variants_v2(datasets_tv[ds], ds, lex_df)
        v2_df.to_csv(RESULTS_DIR / f"variant_candidates_v2_{ds}.csv", index=False, encoding="utf-8")
        corp_g = v2_df[v2_df["source"] == "corpus"]["group_id"].nunique()
        lex_g = v2_df[v2_df["source"] == "lexicon"]["group_id"].nunique()
        v2_summary.append(f"{ds}: corpus_groups={corp_g}, lexicon_groups={lex_g}, total_rows={len(v2_df)}")

    export_detector_check_sample(datasets_tv, seed=seed, datasets=new_ds).to_csv(
        RESULTS_DIR / "detector_check_sample_new_datasets.csv", index=False, encoding="utf-8"
    )
    nat_summary = export_natural_candidates(vocabs, datasets=new_ds)
    nat_summary.to_csv(RESULTS_DIR / "natural_candidates_summary_new_datasets.csv", index=False, encoding="utf-8")

    print("=== NEW DATASETS PREVALENCE OVERALL (TRAIN+VAL) ===")
    print(pd.DataFrame(prev_overall).to_string(index=False))
    print("\n=== NEW DATASETS HATE ASSOCIATION (TRAIN+VAL) ===")
    print(pd.DataFrame(hate_rows).to_string(index=False))
    print("\n=== NEW DATASETS VARIANT CANDIDATES V2 ===")
    for line in v2_summary:
        print(" ", line)
    print("\n=== NEW DATASETS NATURAL CANDIDATES (TEST ONLY) ===")
    print(nat_summary.to_string(index=False))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run RQ1 noise study on train+val and export natural test candidates.")
    parser.add_argument("--all", action="store_true", help="Run RQ1 analyses on original 4 datasets.")
    parser.add_argument(
        "--new-only",
        action="store_true",
        help="Run RQ1 noise study on THAR and Srivastava without overwriting existing dataset outputs.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite new-dataset outputs if they exist.")
    args = parser.parse_args()
    if not args.all and not args.new_only:
        parser.error("Pass --all or --new-only to run noise analysis.")

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["seeds"][0])
    set_seed(seed)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lex_df = pd.read_csv(LEXICON_CSV, encoding="utf-8", keep_default_na=False)
    if args.new_only:
        _run_new_datasets(seed=seed, lex_df=lex_df, force=args.force)
        return

    raw_tv = {
        "hifox": load_dataset_splits("hifox", ["train", "val"]),
        "hasoc2021": load_dataset_splits("hasoc2021", ["train", "val"]),
        "prism": load_dataset_splits("prism", ["train", "val"]),
        "indohatespeech": load_dataset_splits("indohatespeech", ["train", "val"], usable_indo=True),
    }
    vocabs = {ds: build_trainval_vocab(df, min_freq=3) for ds, df in raw_tv.items()}
    datasets_tv = {ds: annotate_detectors(df, leet_vocab=vocabs[ds]) for ds, df in raw_tv.items()}
    indo_unfiltered = annotate_detectors(
        load_dataset_splits("indohatespeech", ["train", "val"], usable_indo=False),
        leet_vocab=vocabs["indohatespeech"],
    )

    prev_overall: list[dict[str, object]] = []
    prev_split: list[dict[str, object]] = []
    prev_lang: list[dict[str, object]] = []
    for ds_label, df in [*datasets_tv.items(), ("indohatespeech_unfiltered", indo_unfiltered)]:
        prev_overall.extend(_prevalence_rows(df, ds_label, []))
        prev_split.extend(_prevalence_rows(df, ds_label, ["split"]))
        prev_lang.extend(_prevalence_rows(df, ds_label, ["lang_flag"]))

    pd.DataFrame(prev_overall).to_csv(RESULTS_DIR / "prevalence_overall.csv", index=False, encoding="utf-8")
    pd.DataFrame(prev_split).to_csv(RESULTS_DIR / "prevalence_by_split.csv", index=False, encoding="utf-8")
    pd.DataFrame(prev_lang).to_csv(RESULTS_DIR / "prevalence_by_lang_flag.csv", index=False, encoding="utf-8")

    # HiFoX emoji_tag & other_tag breakdown
    tag_counts: Counter[str] = Counter()
    other_tag_counts: Counter[str] = Counter()
    for spans in datasets_tv["hifox"]["spans_emoji_tag"]:
        tag_counts.update(spans)
    for spans in datasets_tv["hifox"]["spans_other_tag"]:
        other_tag_counts.update(spans)
    pd.DataFrame([{"tag": t, "count": c} for t, c in tag_counts.most_common()]).to_csv(
        RESULTS_DIR / "hifox_emoji_tags.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame([{"tag": t, "count": c} for t, c in other_tag_counts.most_common()]).to_csv(
        RESULTS_DIR / "hifox_other_tags.csv", index=False, encoding="utf-8"
    )

    sp_rows: list[dict[str, object]] = []
    for ds_label, df in datasets_tv.items():
        sp_rows.extend(compute_spelling_table(df, ds_label))
    pd.DataFrame(sp_rows).to_csv(RESULTS_DIR / "spelling_variants_summary.csv", index=False, encoding="utf-8")

    hate_rows: list[dict[str, object]] = []
    for ds_label, df in [*datasets_tv.items(), ("indohatespeech_unfiltered", indo_unfiltered)]:
        hate_rows.extend(compute_hate_association(df, ds_label))
    hate_df = pd.DataFrame(hate_rows)
    hate_df.to_csv(RESULTS_DIR / "hate_association.csv", index=False, encoding="utf-8")

    v2_summary: list[str] = []
    for ds_label, df in datasets_tv.items():
        discover_variants(df, ds_label).to_csv(RESULTS_DIR / f"variant_candidates_{ds_label}.csv", index=False, encoding="utf-8")
        v2_df = discover_variants_v2(df, ds_label, lex_df)
        v2_df.to_csv(RESULTS_DIR / f"variant_candidates_v2_{ds_label}.csv", index=False, encoding="utf-8")
        corp_g = v2_df[v2_df["source"] == "corpus"]["group_id"].nunique()
        lex_g = v2_df[v2_df["source"] == "lexicon"]["group_id"].nunique()
        v2_summary.append(f"{ds_label}: corpus_groups={corp_g}, lexicon_groups={lex_g}, total_rows={len(v2_df)}")

    rates_yaml = build_noise_rates_yaml(datasets_tv)
    NOISE_RATES_YAML.write_text(yaml.safe_dump(rates_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    export_detector_check_sample(datasets_tv, seed=seed).to_csv(
        RESULTS_DIR / "detector_check_sample.csv", index=False, encoding="utf-8"
    )
    nat_summary = export_natural_candidates(vocabs)
    nat_summary.to_csv(RESULTS_DIR / "natural_candidates_summary.csv", index=False, encoding="utf-8")

    print("=== PREVALENCE OVERALL (TRAIN+VAL) ===")
    print(pd.DataFrame(prev_overall).to_string(index=False))
    print("\n=== HIFOX OTHER TAGS ===", other_tag_counts.most_common())
    print("\n=== VARIANT CANDIDATES V2 SUMMARY ===")
    for line in v2_summary:
        print(" ", line)
    print("\n=== NATURAL CANDIDATES (TEST ONLY) ===")
    print(nat_summary.to_string(index=False))


if __name__ == "__main__":
    main()
