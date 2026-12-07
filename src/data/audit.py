"""Audit processed datasets and flags, writing tables to results/data_analysis/.

Run with:
    python -m src.data.audit --all
"""

from __future__ import annotations

import argparse
import itertools
import pathlib
import re
import sys

import pandas as pd
import yaml

from src.data.text_utils import clean_for_flags, normalize_for_dedup
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "data_analysis"

DATASETS = ["hifox", "prism", "hasoc2021", "indohatespeech"]
ID_STOPWORDS = {"yang", "dan", "tidak", "ini", "itu", "dengan", "untuk"}
PT_STOPWORDS = {"nao", "para", "que", "uma", "com", "mais"}
ALPHA_RE = re.compile(r"[a-z]+")
TAG_RE = re.compile(r"<[a-zA-Z0-9_]+>")


def load_processed_with_flags(ds: str) -> pd.DataFrame:
    """Load all processed splits and join derived flags on (id, split)."""
    parts = [pd.read_csv(PROCESSED_DIR / f"{ds}_{sp}.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False)
             for sp in ["train", "val", "test"]]
    df = pd.concat(parts, ignore_index=True)
    flags = pd.read_csv(PROCESSED_DIR / f"{ds}_flags.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False)
    merged = df.merge(flags, on=["id", "split"], how="inner", validate="one_to_one")
    if len(merged) != len(df):
        raise ValueError(f"[{ds}] Flag join mismatch: df={len(df)}, merged={len(merged)}")
    return merged


def audit_split_summary(all_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute per-dataset and per-split sizes, hate rates, lengths, duplicates, leakage, conflicts."""
    rows: list[dict[str, object]] = []
    for ds, df in all_dfs.items():
        for sp in ["train", "val", "test"]:
            sub = df[df["split"] == sp]
            n = len(sub)
            hate_n = int((sub["hate"] == 1).sum())
            rows.append(
                {
                    "dataset": ds,
                    "split": sp,
                    "rows": n,
                    "hate_1": hate_n,
                    "hate_0": int((sub["hate"] == 0).sum()),
                    "hate_rate": round(hate_n / n, 4) if n else 0.0,
                    "is_empty": int(sub["is_empty"].astype(str).isin(["True", "true", "1"]).sum()),
                    "dup_in_split": int(sub["dup_in_split"].astype(str).isin(["True", "true", "1"]).sum()),
                    "dup_in_other_split": int(sub["dup_in_other_split"].astype(str).isin(["True", "true", "1"]).sum()),
                    "label_conflict": int(sub["label_conflict"].astype(str).isin(["True", "true", "1"]).sum()),
                    "words_mean": round(float(sub["n_words"].astype(float).mean()), 2),
                    "words_median": float(sub["n_words"].astype(float).median()),
                    "words_p95": float(sub["n_words"].astype(float).quantile(0.95)),
                    "words_max": int(sub["n_words"].astype(int).max()),
                    "chars_mean": round(float(sub["n_chars"].astype(float).mean()), 2),
                    "chars_median": float(sub["n_chars"].astype(float).median()),
                    "chars_p95": float(sub["n_chars"].astype(float).quantile(0.95)),
                    "chars_max": int(sub["n_chars"].astype(int).max()),
                }
            )
    return pd.DataFrame(rows)


def audit_lang_flags(all_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute lang_flag distribution overall and per hate label for each dataset."""
    rows: list[dict[str, object]] = []
    for ds, df in all_dfs.items():
        total = len(df)
        overall = df["lang_flag"].value_counts()
        for lf, cnt in overall.items():
            h1 = int(((df["lang_flag"] == lf) & (df["hate"] == 1)).sum())
            h0 = int(((df["lang_flag"] == lf) & (df["hate"] == 0)).sum())
            rows.append(
                {
                    "dataset": ds,
                    "lang_flag": lf,
                    "count": int(cnt),
                    "share": round(int(cnt) / total, 4) if total else 0.0,
                    "hate_0": h0,
                    "hate_1": h1,
                    "hate_rate": round(h1 / int(cnt), 4) if cnt else 0.0,
                }
            )
    return pd.DataFrame(rows)


def audit_hifox(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HiFoX label breakdown (fake, target, severity) plus stopword and preprocessing checks."""
    split_rows: list[dict[str, object]] = []
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        split_rows.append(
            {
                "split": sp,
                "rows": len(sub),
                "fake_1": int((sub["fake"].astype(int) == 1).sum()),
                "fake_0": int((sub["fake"].astype(int) == 0).sum()),
                "target_I": int((sub["target"] == "I").sum()),
                "target_O": int((sub["target"] == "O").sum()),
                "target_R": int((sub["target"] == "R").sum()),
                "severity_L": int((sub["severity"] == "L").sum()),
                "severity_M": int((sub["severity"] == "M").sum()),
                "severity_H": int((sub["severity"] == "H").sum()),
            }
        )

    id_rows = 0
    pt_rows = 0
    has_user_tag = 0
    has_other_tag = 0
    has_any_tag = 0
    non_lower = 0

    for text in df["text"]:
        if text != text.lower():
            non_lower += 1
        tags = TAG_RE.findall(text)
        if tags:
            has_any_tag += 1
            if "<user>" in tags:
                has_user_tag += 1
            if any(t != "<user>" for t in tags):
                has_other_tag += 1

        tokens = set(ALPHA_RE.findall(clean_for_flags(text).lower()))
        if len(tokens & ID_STOPWORDS) >= 2:
            id_rows += 1
        if len(tokens & PT_STOPWORDS) >= 2:
            pt_rows += 1

    total = len(df)
    checks_df = pd.DataFrame(
        [
            {"metric": "roman_likely_english_rows", "value": int((df["lang_flag"] == "roman_likely_english").sum())},
            {"metric": "devanagari_or_mixed_rows", "value": int((df["lang_flag"] == "devanagari_or_mixed").sum())},
            {"metric": "no_letters_rows", "value": int((df["lang_flag"] == "no_letters").sum())},
            {"metric": "likely_indonesian_rows_ge2_sw", "value": id_rows},
            {"metric": "likely_portuguese_rows_ge2_sw", "value": pt_rows},
            {"metric": "rows_with_user_tag", "value": has_user_tag},
            {"metric": "share_with_user_tag", "value": round(has_user_tag / total, 4)},
            {"metric": "rows_with_emoji_or_other_tag", "value": has_other_tag},
            {"metric": "share_with_emoji_or_other_tag", "value": round(has_other_tag / total, 4)},
            {"metric": "rows_with_any_angle_tag", "value": has_any_tag},
            {"metric": "share_with_any_angle_tag", "value": round(has_any_tag / total, 4)},
            {"metric": "non_lowercase_rows", "value": non_lower},
        ]
    )
    return pd.DataFrame(split_rows), checks_df


def audit_hasoc(df: pd.DataFrame) -> pd.DataFrame:
    """HASOC conversation, topic, and level counts per split."""
    rows: list[dict[str, object]] = []
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        rows.append(
            {
                "split": sp,
                "tweets": len(sub),
                "conversations": int(sub["conv_id"].nunique()),
                "parent": int((sub["level"] == "parent").sum()),
                "comment": int((sub["level"] == "comment").sum()),
                "reply": int((sub["level"] == "reply").sum()),
                "topics": json_str(sub.groupby("topic")["conv_id"].nunique().to_dict()),
            }
        )
    return pd.DataFrame(rows)


def json_str(d: dict[str, int]) -> str:
    """Compact sorted dict representation for CSV cells."""
    return "; ".join(f"{k}:{d[k]}" for k in sorted(d))


def audit_prism(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PRISM Hinglish-only label balance per split and 150-row sample for human review."""
    hing = df[df["lang"] == "hinglish"]
    rows: list[dict[str, object]] = []
    for sp in ["train", "val", "test"]:
        sub = hing[hing["split"] == sp]
        n = len(sub)
        h1 = int((sub["hate"] == 1).sum())
        rows.append(
            {
                "split": sp,
                "hinglish_rows": n,
                "hate_0": int((sub["hate"] == 0).sum()),
                "hate_1": h1,
                "hate_rate": round(h1 / n, 4) if n else 0.0,
            }
        )

    sample = hing.sample(n=150, random_state=seed)[["dataset", "split", "id", "text", "label_original"]].copy()
    sample["my_label"] = ""
    sample["notes"] = ""
    return pd.DataFrame(rows), sample


def audit_cross_dataset_overlap(all_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count exact normalized text duplicates between every pair of datasets."""
    norm_sets: dict[str, set[str]] = {}
    norm_lists: dict[str, list[str]] = {}
    for ds, df in all_dfs.items():
        norms = [n for n in df["text"].map(lambda t: normalize_for_dedup(t, strip_social=True)) if n]
        norm_lists[ds] = norms
        norm_sets[ds] = set(norms)

    rows: list[dict[str, object]] = []
    for a, b in itertools.combinations(DATASETS, 2):
        shared = norm_sets[a] & norm_sets[b]
        rows_in_a = sum(1 for n in norm_lists[a] if n in shared)
        rows_in_b = sum(1 for n in norm_lists[b] if n in shared)
        rows.append(
            {
                "dataset_a": a,
                "dataset_b": b,
                "shared_unique_texts": len(shared),
                "matching_rows_in_a": rows_in_a,
                "matching_rows_in_b": rows_in_b,
            }
        )
    return pd.DataFrame(rows)


def audit_indohatespeech_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Verify Indo-HateSpeech usable HS0+HS1 count against 73,868."""
    counts = df["label_original"].value_counts().to_dict()
    hs0_hs1 = int(counts.get("HS0", 0)) + int(counts.get("HS1", 0))
    return pd.DataFrame(
        [
            {"metric": "usable_HS0", "count": int(counts.get("HS0", 0))},
            {"metric": "usable_HS1", "count": int(counts.get("HS1", 0))},
            {"metric": "usable_HSN", "count": int(counts.get("HSN", 0))},
            {"metric": "usable_HS0_plus_HS1", "count": hs0_hs1},
            {"metric": "expected_kar_et_al_HS0_HS1", "count": 73868},
            {"metric": "usable_all_HS0_HS1_HSN", "count": len(df)},
        ]
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Audit processed datasets and write summary tables.")
    parser.add_argument("--all", action="store_true", help="Audit all 4 processed datasets.")
    args = parser.parse_args()
    if not args.all:
        parser.error("Pass --all to audit all datasets.")

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["seeds"][0])
    set_seed(seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_dfs = {ds: load_processed_with_flags(ds) for ds in DATASETS}

    split_summary = audit_split_summary(all_dfs)
    lang_dist = audit_lang_flags(all_dfs)
    hifox_splits, hifox_checks = audit_hifox(all_dfs["hifox"])
    hasoc_extras = audit_hasoc(all_dfs["hasoc2021"])
    prism_hing, prism_sample = audit_prism(all_dfs["prism"], seed=seed)
    cross_overlap = audit_cross_dataset_overlap(all_dfs)
    indo_check = audit_indohatespeech_counts(all_dfs["indohatespeech"])

    split_summary.to_csv(OUT_DIR / "split_summary.csv", index=False, encoding="utf-8")
    lang_dist.to_csv(OUT_DIR / "lang_flag_distribution.csv", index=False, encoding="utf-8")
    hifox_splits.to_csv(OUT_DIR / "hifox_extras.csv", index=False, encoding="utf-8")
    hifox_checks.to_csv(OUT_DIR / "hifox_checks.csv", index=False, encoding="utf-8")
    hasoc_extras.to_csv(OUT_DIR / "hasoc_extras.csv", index=False, encoding="utf-8")
    prism_hing.to_csv(OUT_DIR / "prism_hinglish_balance.csv", index=False, encoding="utf-8")
    prism_sample.to_csv(OUT_DIR / "prism_label_audit_sample.csv", index=False, encoding="utf-8")
    cross_overlap.to_csv(OUT_DIR / "cross_dataset_overlap.csv", index=False, encoding="utf-8")
    indo_check.to_csv(OUT_DIR / "indohatespeech_label_check.csv", index=False, encoding="utf-8")

    print("=== SPLIT SUMMARY ===")
    print(split_summary.to_string(index=False))
    print("\n=== LANG FLAG DISTRIBUTION ===")
    print(lang_dist.to_string(index=False))
    print("\n=== HIFOX CHECKS ===")
    print(hifox_checks.to_string(index=False))
    print("\n=== HASOC EXTRAS ===")
    print(hasoc_extras.to_string(index=False))
    print("\n=== PRISM HINGLISH ===")
    print(prism_hing.to_string(index=False))
    print("\n=== CROSS-DATASET OVERLAP ===")
    print(cross_overlap.to_string(index=False))
    print("\n=== INDO-HATESPEECH COUNT CHECK ===")
    print(indo_check.to_string(index=False))


if __name__ == "__main__":
    main()
