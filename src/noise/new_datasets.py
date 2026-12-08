"""Audit, RQ1 noise analysis, and synthetic noise generation for newly integrated datasets.

Targets `srivastava` (Hate_speech_dataset.csv) and `thar` (THAR-Dataset.csv) without
modifying or overwriting any existing outputs for hifox, prism, hasoc2021, or indohatespeech.

Run with:
    python -m src.noise.new_datasets --all
"""

from __future__ import annotations

import argparse
import itertools
import math
import pathlib
import sys

import pandas as pd
import yaml
from scipy.stats import fisher_exact, mannwhitneyu

from src.data.audit import audit_lang_flags, audit_split_summary, load_processed_with_flags
from src.data.text_utils import normalize_for_dedup
from src.noise.generate import (
    ALL_SINGLE_TYPES,
    FAMILY_A,
    RESOURCES,
    _stream_rng,
    _tokenize,
    perturb,
)
from src.noise.run import (
    DATA_NOISE_DIR,
    NATURAL_DETECTORS,
    PROCESSED_DIR,
    RESULTS_DIR,
    SAMPLE_DETECTORS,
    annotate_detectors,
    build_noise_rates_yaml,
    build_trainval_vocab,
    compute_spelling_table,
    discover_variants_v2,
    wilson_ci,
)
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
LEXICON_CSV = PROCESSED_DIR / "lexicon_mathur2018.csv"
AUDIT_DIR = ROOT / "results" / "data_analysis"
NOISY_DIR = ROOT / "data" / "noisy"
NEW_RATES_YAML = ROOT / "configs" / "noise_rates_new_datasets.yaml"

NEW_DATASETS = ["srivastava", "thar"]
EXISTING_DATASETS = ["hifox", "prism", "hasoc2021", "indohatespeech"]


def _with_target_flag(df: pd.DataFrame, ds: str) -> pd.DataFrame:
    """Create a view with binary `_target` (1=hate or AntiReligion) without altering saved schemas."""
    out = df.copy()
    if "hate" in out.columns:
        out["hate"] = out["hate"].astype(int)
        out["_target"] = out["hate"]
    else:
        out["_target"] = (out["subtask1"] == "AntiReligion").astype(int)
    return out


def _class_association_rows(df: pd.DataFrame, ds_label: str, target_desc: str) -> list[dict[str, object]]:
    """Compute overall and length-binned Fisher exact association against `_target`."""
    rows: list[dict[str, object]] = []
    nw = df["n_words"].astype(int)
    strata = [
        ("overall", df),
        ("len_le_8", df[nw <= 8]),
        ("len_9_20", df[(nw >= 9) & (nw <= 20)]),
        ("len_gt_20", df[nw > 20]),
    ]
    for stratum, sub in strata:
        noisy = sub[sub["det_char_any"]]
        clean = sub[~sub["det_char_any"]]
        n_noisy, h_noisy = len(noisy), int((noisy["_target"] == 1).sum())
        n_clean, h_clean = len(clean), int((clean["_target"] == 1).sum())
        table = [[h_noisy, n_noisy - h_noisy], [h_clean, n_clean - h_clean]]
        odds_ratio, p_val = (
            fisher_exact(table, alternative="two-sided") if (n_noisy > 0 and n_clean > 0) else (float("nan"), 1.0)
        )
        rows.append(
            {
                "dataset": ds_label,
                "target_definition": target_desc,
                "stratum": stratum,
                "n_noisy": n_noisy,
                "target1_noisy": h_noisy,
                "target1_rate_noisy": round(h_noisy / n_noisy, 4) if n_noisy else float("nan"),
                "n_clean": n_clean,
                "target1_clean": h_clean,
                "target1_rate_clean": round(h_clean / n_clean, 4) if n_clean else float("nan"),
                "odds_ratio": round(float(odds_ratio), 4) if not math.isnan(odds_ratio) else float("nan"),
                "fisher_p": float(f"{p_val:.4e}"),
            }
        )
    return rows


def run_audit(new_dfs: dict[str, pd.DataFrame]) -> None:
    """Audit split counts, class balance, lang flags, and cross-dataset overlap for new datasets."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # Split summary (adapt THAR to binary AntiReligion rate while keeping task column explicit)
    sum_views = {}
    for ds, df in new_dfs.items():
        v = _with_target_flag(df, ds)
        v["hate"] = v["_target"]
        sum_views[ds] = v

    split_summary = audit_split_summary(sum_views).rename(
        columns={"hate_1": "pos_1", "hate_0": "neg_0", "hate_rate": "pos_rate"}
    )
    split_summary["pos_definition"] = split_summary["dataset"].map(
        {"srivastava": "hate==1", "thar": "subtask1==AntiReligion"}
    )
    split_summary.to_csv(AUDIT_DIR / "new_datasets_split_summary.csv", index=False, encoding="utf-8")

    lang_dist = audit_lang_flags(sum_views).rename(
        columns={"hate_0": "neg_0", "hate_1": "pos_1", "hate_rate": "pos_rate"}
    )
    lang_dist.to_csv(AUDIT_DIR / "new_datasets_lang_flag.csv", index=False, encoding="utf-8")

    # Cross-dataset overlap against existing 4 datasets and between new datasets
    all_norms: dict[str, set[str]] = {}
    all_lists: dict[str, list[str]] = {}
    for ds in EXISTING_DATASETS + NEW_DATASETS:
        df = load_processed_with_flags(ds) if ds in EXISTING_DATASETS else new_dfs[ds]
        norms = [n for n in df["text"].map(lambda t: normalize_for_dedup(t, strip_social=True)) if n]
        all_lists[ds] = norms
        all_norms[ds] = set(norms)

    ov_rows: list[dict[str, object]] = []
    for ds_new in NEW_DATASETS:
        for ds_other in EXISTING_DATASETS + [d for d in NEW_DATASETS if d > ds_new]:
            shared = all_norms[ds_new] & all_norms[ds_other]
            ov_rows.append(
                {
                    "dataset_a": ds_new,
                    "dataset_b": ds_other,
                    "shared_unique_texts": len(shared),
                    "matching_rows_in_a": sum(1 for n in all_lists[ds_new] if n in shared),
                    "matching_rows_in_b": sum(1 for n in all_lists[ds_other] if n in shared),
                }
            )
    pd.DataFrame(ov_rows).to_csv(AUDIT_DIR / "new_datasets_overlap.csv", index=False, encoding="utf-8")

    print("=== NEW DATASETS SPLIT SUMMARY ===")
    print(split_summary.to_string(index=False))
    print("\n=== NEW DATASETS CROSS-DATASET OVERLAP ===")
    print(pd.DataFrame(ov_rows).to_string(index=False))


def run_noise_analysis(new_dfs: dict[str, pd.DataFrame], seed: int) -> dict[tuple[str, str], float]:
    """Run train+val noise prevalence, variant discovery v2, and test natural-candidate export."""
    from src.noise.run import _prevalence_rows

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_NOISE_DIR.mkdir(parents=True, exist_ok=True)
    lex_df = pd.read_csv(LEXICON_CSV, encoding="utf-8", keep_default_na=False)

    tv_raw = {ds: _with_target_flag(df[df["split"].isin(["train", "val"])], ds) for ds, df in new_dfs.items()}
    vocabs = {ds: build_trainval_vocab(df, min_freq=3) for ds, df in tv_raw.items()}
    tv_ann = {ds: annotate_detectors(df, leet_vocab=vocabs[ds]) for ds, df in tv_raw.items()}

    prev_overall, prev_split, prev_lang = [], [], []
    sp_rows, assoc_rows = [], []
    target_desc = {"srivastava": "hate==1", "thar": "subtask1==AntiReligion"}

    for ds, df in tv_ann.items():
        prev_overall.extend(_prevalence_rows(df, ds, []))
        prev_split.extend(_prevalence_rows(df, ds, ["split"]))
        prev_lang.extend(_prevalence_rows(df, ds, ["lang_flag"]))
        sp_rows.extend(compute_spelling_table(df, ds))
        assoc_rows.extend(_class_association_rows(df, ds, target_desc[ds]))

        v2_df = discover_variants_v2(df, ds, lex_df)
        v2_df.to_csv(RESULTS_DIR / f"variant_candidates_v2_{ds}.csv", index=False, encoding="utf-8")

    pd.DataFrame(prev_overall).to_csv(RESULTS_DIR / "new_datasets_prevalence_overall.csv", index=False, encoding="utf-8")
    pd.DataFrame(prev_split).to_csv(RESULTS_DIR / "new_datasets_prevalence_by_split.csv", index=False, encoding="utf-8")
    pd.DataFrame(prev_lang).to_csv(RESULTS_DIR / "new_datasets_prevalence_by_lang_flag.csv", index=False, encoding="utf-8")
    pd.DataFrame(sp_rows).to_csv(RESULTS_DIR / "new_datasets_spelling_variants_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(assoc_rows).to_csv(RESULTS_DIR / "new_datasets_class_association.csv", index=False, encoding="utf-8")

    rates_yaml = build_noise_rates_yaml(tv_ann)
    NEW_RATES_YAML.write_text(yaml.safe_dump(rates_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # Detector check sample (train+val)
    det_rows: list[dict[str, object]] = []
    for ds, df in tv_ann.items():
        for det in SAMPLE_DETECTORS:
            flagged = df[df[f"det_{det}"]]
            if flagged.empty:
                continue
            sampled = flagged.sample(n=min(15, len(flagged)), random_state=seed)
            for r in sampled.itertuples():
                det_rows.append(
                    {
                        "dataset": ds,
                        "id": r.id,
                        "detector": det,
                        "matched_span": "; ".join(getattr(r, f"spans_{det}")[:5]),
                        "text": r.cleaned_text,
                        "my_verdict": "",
                        "notes": "",
                    }
                )
    pd.DataFrame(det_rows).to_csv(RESULTS_DIR / "detector_check_sample_new_datasets.csv", index=False, encoding="utf-8")

    # Test-split natural candidates (strictly test split)
    nat_summary: list[dict[str, object]] = []
    for ds, full_df in new_dfs.items():
        test_df = annotate_detectors(_with_target_flag(full_df[full_df["split"] == "test"], ds), leet_vocab=vocabs[ds])
        mask = pd.Series(False, index=test_df.index)
        for det in NATURAL_DETECTORS:
            mask = mask | test_df[f"det_{det}"]
        cand = test_df[mask].copy()
        fired_lists = [
            ",".join(d for d in NATURAL_DETECTORS if bool(cand.at[idx, f"det_{d}"])) for idx in cand.index
        ]
        lbl_col = "hate" if "hate" in cand.columns else "subtask1"
        out = pd.DataFrame(
            {
                "id": cand["id"].values,
                "dataset": ds,
                "split": cand["split"].values,
                "text": cand["text"].values,
                "detectors_fired": fired_lists,
                lbl_col: cand[lbl_col].values,
                "canonical_text": "",
            }
        )
        out.to_csv(DATA_NOISE_DIR / f"natural_candidates_{ds}.csv", index=False, encoding="utf-8")
        nat_summary.append(
            {
                "dataset": ds,
                "test_rows": len(test_df),
                "total_candidates": len(out),
                **{f"det_{d}": int(cand[f"det_{d}"].sum()) for d in NATURAL_DETECTORS},
            }
        )

    print("\n=== NEW DATASETS NOISE PREVALENCE (TRAIN+VAL) ===")
    print(pd.DataFrame(prev_overall).to_string(index=False))
    print("\n=== NEW DATASETS NATURAL CANDIDATES (TEST ONLY) ===")
    print(pd.DataFrame(nat_summary).to_string(index=False))

    rate_map: dict[tuple[str, str], float] = {}
    for ds, ds_info in rates_yaml.items():
        for det, info in ds_info["detectors"].items():
            if info.get("per_text") is not None:
                rate_map[(ds, det)] = float(info["per_text"]["rate"])
    return rate_map


def run_synthetic_generation(
    new_dfs: dict[str, pd.DataFrame],
    rate_map: dict[tuple[str, str], float],
    test_seed: int,
    train_seed: int,
) -> None:
    """Generate Unicode-style noisy test/train CSVs and validation samples for new datasets."""
    NOISY_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rate_key_map = {
        "spelling_seen": "spelling_variant",
        "spelling_unseen": "spelling_variant",
        "punct_repeat": "repeated_punct",
    }
    test_types = [
        "spelling_seen",
        "spelling_unseen",
        "elongation",
        "masking",
        "leet",
        "emoji",
        "emoji_glued",
        "script_mix",
        "punct_repeat",
        "missing_space",
        "mixed",
    ]

    report_rows: list[dict[str, object]] = []
    file_count = 0

    for ds, full_df in new_dfs.items():
        test_df = _with_target_flag(full_df[full_df["split"] == "test"], ds)
        lbl_cols = ["hate"] if ds == "srivastava" else ["subtask1", "subtask2"]

        for ntype in test_types:
            for level in ["low", "medium", "high"]:
                rng = _stream_rng(test_seed, f"{ds}:test:{ntype}:{level}")
                noisy_texts, n_changes_list, changed_list = [], [], []
                for txt in test_df["text"]:
                    t_noisy, n_ch = perturb(txt, ntype, level, rng, style="unicode")
                    noisy_texts.append(t_noisy)
                    n_changes_list.append(n_ch)
                    changed_list.append(int(n_ch > 0))

                payload: dict[str, object] = {
                    "id": test_df["id"].values,
                    "text_orig": test_df["text"].values,
                    "text_noisy": noisy_texts,
                    "noise_type": ntype,
                    "level": level,
                    "changed": changed_list,
                    "n_changes": n_changes_list,
                }
                for lc in lbl_cols:
                    payload[lc] = test_df[lc].values
                out_df = pd.DataFrame(payload)
                out_df.to_csv(NOISY_DIR / f"{ds}_test_{ntype}_{level}.csv", index=False, encoding="utf-8")
                file_count += 1

                # Class-balance check
                out_df["_target"] = test_df["_target"].values
                t0 = out_df[out_df["_target"] == 0]
                t1 = out_df[out_df["_target"] == 1]
                c0, c1 = int(t0["changed"].sum()), int(t1["changed"].sum())
                _, fisher_p = (
                    fisher_exact([[c1, len(t1) - c1], [c0, len(t0) - c0]], alternative="two-sided")
                    if (len(t0) > 0 and len(t1) > 0)
                    else (1.0, 1.0)
                )
                _, mw_p = (
                    mannwhitneyu(t1["n_changes"], t0["n_changes"], alternative="two-sided")
                    if (len(t0) > 0 and len(t1) > 0 and out_df["n_changes"].nunique() > 1)
                    else (0.0, 1.0)
                )
                nat_rate = rate_map.get((ds, rate_key_map.get(ntype, ntype)), float("nan"))
                report_rows.append(
                    {
                        "dataset": ds,
                        "split": "test",
                        "noise_type": ntype,
                        "level": level,
                        "rows": len(out_df),
                        "changed_rows": int(out_df["changed"].sum()),
                        "changed_rate": round(float(out_df["changed"].mean()), 4),
                        "mean_n_changes": round(float(out_df["n_changes"].mean()), 4),
                        "natural_rate": round(nat_rate, 4) if not math.isnan(nat_rate) else "n/a",
                        "fisher_p_changed": float(f"{fisher_p:.4e}"),
                        "mw_p_edits": float(f"{mw_p:.4e}"),
                    }
                )

        # Train augmentations (isolated train RNG stream, train_forms only)
        train_df = full_df[full_df["split"] == "train"]
        for fname, type_pool in [
            (f"{ds}_train_augA.csv", FAMILY_A),
            (f"{ds}_train_augAll.csv", ALL_SINGLE_TYPES + ["mixed"]),
        ]:
            rng = _stream_rng(train_seed, fname)
            aug_rows: list[dict[str, object]] = []
            for r in train_df.itertuples():
                ntype = rng.choice(type_pool)
                lvl = rng.choice(["low", "medium", "high"])
                t_noisy, _ = perturb(r.text, ntype, lvl, rng, style="unicode", variant_split="train_forms")
                row_obj: dict[str, object] = {
                    "id": r.id,
                    "text_orig": r.text,
                    "text_noisy": t_noisy,
                    "noise_type": ntype,
                    "level": lvl,
                }
                for lc in lbl_cols:
                    row_obj[lc] = getattr(r, lc)
                aug_rows.append(row_obj)
            pd.DataFrame(aug_rows).to_csv(NOISY_DIR / fname, index=False, encoding="utf-8")
            file_count += 1

        # Generator validation sample (20 per type x 9 types from val, medium)
        val_df = full_df[full_df["split"] == "val"]
        val_types = [
            "spelling_variation",
            "elongation",
            "masking",
            "leet",
            "emoji",
            "script_mix",
            "punct_repeat",
            "missing_space",
            "mixed",
        ]
        val_rows: list[dict[str, object]] = []
        lex_words: set[str] = RESOURCES["lex_words"]  # type: ignore[assignment]
        for ntype in val_types:
            rng = _stream_rng(train_seed, f"gen_val:{ds}:{ntype}")
            if ntype == "masking":
                elig = val_df["text"].map(
                    lambda t: any(k == "alpha" and len(v) >= 3 and v.lower() in lex_words for k, v in _tokenize(t))
                )
                pool_df = val_df[elig]
            else:
                pool_df = val_df
            sampled = pool_df.sample(n=min(20, len(pool_df)), random_state=train_seed)
            for r in sampled.itertuples():
                t_noisy, _ = perturb(r.text, ntype, "medium", rng, style="unicode", variant_split="test_forms")
                val_rows.append(
                    {
                        "id": r.id,
                        "noise_type": ntype,
                        "text_orig": r.text,
                        "text_noisy": t_noisy,
                        "readable": "",
                        "meaning_preserved": "",
                        "realistic": "",
                        "notes": "",
                        "annotator": "",
                    }
                )
        pd.DataFrame(val_rows).to_csv(
            RESULTS_DIR / f"generator_validation_sample_{ds}.csv", index=False, encoding="utf-8"
        )

    pd.DataFrame(report_rows).to_csv(
        RESULTS_DIR / "generator_report_new_datasets.csv", index=False, encoding="utf-8"
    )
    print(f"\nGenerated {file_count} noisy files in data/noisy/ and generator reports in results/noise/.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Audit, noise analysis, and synthetic generation for srivastava & thar.")
    parser.add_argument("--all", action="store_true", help="Run all new-dataset stages.")
    args = parser.parse_args()
    if not args.all:
        parser.error("Pass --all to run.")

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    train_seed = int(cfg["seeds"][0])  # 13
    test_seed = int(cfg["seeds"][2])   # 2026
    set_seed(train_seed)

    new_dfs = {ds: load_processed_with_flags(ds) for ds in NEW_DATASETS}
    run_audit(new_dfs)
    rate_map = run_noise_analysis(new_dfs, seed=train_seed)
    run_synthetic_generation(new_dfs, rate_map, test_seed=test_seed, train_seed=train_seed)


if __name__ == "__main__":
    main()
