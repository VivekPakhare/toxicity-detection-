"""Build processed datasets, deterministic splits, and derived text/duplicate flags.

Run with:
    python -m src.data.build --all
    python -m src.data.build --all --force
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

from src.data.inventory import read_xlsx_rows
from src.data.text_utils import compute_text_flags, load_word_list, normalize_for_dedup
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
PATHS_PATH = ROOT / "configs" / "paths.yaml"
WORDS_PATH = ROOT / "configs" / "hindi_roman_words.txt"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"

COMMON_COLS = ["dataset", "split", "id", "text", "hate", "label_original"]
DATASET_COLS = {
    "hifox": COMMON_COLS + ["fake", "target", "severity"],
    "prism": COMMON_COLS + ["lang"],
    "hasoc2021": COMMON_COLS + ["conv_id", "topic", "level", "parent_id"],
    "indohatespeech": COMMON_COLS,
    "srivastava": COMMON_COLS + ["lang_source"],
    "thar": ["dataset", "split", "id", "text", "subtask1", "subtask2", "label_original"],
}


def load_hifox(base_dir: pathlib.Path) -> pd.DataFrame:
    """Load HiFoX Task A and Task B splits, verify line counts, and join on Id."""
    frames: list[pd.DataFrame] = []
    for split_cap, split_low in [("Train", "train"), ("Val", "val"), ("Test", "test")]:
        fa = base_dir / f"{split_cap}_Task_A.csv"
        fb = base_dir / f"{split_cap}_Task_B.csv"
        raw_a = len(fa.read_text(encoding="utf-8").splitlines())
        raw_b = len(fb.read_text(encoding="utf-8").splitlines())

        dfa = pd.read_csv(fa, encoding="utf-8", dtype={"Id": str}, keep_default_na=False)
        dfb = pd.read_csv(fb, encoding="utf-8", dtype={"Id": str}, keep_default_na=False)

        unmatched_a = set(dfa["Id"]) - set(dfb["Id"])
        unmatched_b = set(dfb["Id"]) - set(dfa["Id"])
        if unmatched_a or unmatched_b:
            raise ValueError(f"HiFoX {split_low} unmatched IDs: A-B={len(unmatched_a)}, B-A={len(unmatched_b)}")

        multiline = int(dfa["Tweet"].str.contains(r"[\r\n]", regex=True).sum())
        print(
            f"[hifox/{split_low}] raw_lines A={raw_a} B={raw_b} | "
            f"parsed A={len(dfa)} B={len(dfb)} | multiline={multiline} | unmatched=0"
        )

        merged = dfa.merge(dfb[["Id", "Target", "Severity"]], on="Id", how="inner")
        frames.append(
            pd.DataFrame(
                {
                    "dataset": "hifox",
                    "split": split_low,
                    "id": merged["Id"].astype(str),
                    "text": merged["Tweet"],
                    "hate": merged["Hate"].astype(int),
                    "label_original": "hate=" + merged["Hate"].astype(str) + ",fake=" + merged["Fake"].astype(str),
                    "fake": merged["Fake"].astype(int),
                    "target": merged["Target"],
                    "severity": merged["Severity"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_prism(base_dir: pathlib.Path) -> pd.DataFrame:
    """Load PRISM official cleaned train/val/test splits."""
    frames: list[pd.DataFrame] = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(base_dir / "data" / f"{split}.csv", encoding="utf-8", keep_default_na=False)
        ids = [f"{split}_{i:05d}" for i in range(len(df))]
        print(f"[prism/{split}] rows={len(df)}")
        frames.append(
            pd.DataFrame(
                {
                    "dataset": "prism",
                    "split": split,
                    "id": ids,
                    "text": df["text"],
                    "hate": df["label"].astype(int),
                    "label_original": df["label"].astype(str),
                    "lang": df["lang"].astype(str),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _norm_hasoc_topic(name: str) -> str:
    """Normalize HASOC topic folder spelling (merge casteism/castesism)."""
    low = name.strip().lower()
    return "casteism" if low == "castesism" else low


def load_hasoc(base_dir: pathlib.Path, seed: int) -> pd.DataFrame:
    """Load HASOC 2021 Subtask 2 conversations and carve a 15% grouped/stratified val split from train."""
    split_dirs = {
        "train_all": base_dir / "hasoc2021_train" / "data" / "train",
        "test": base_dir / "hasoc2021_test" / "test",
    }
    label_map = {"NONE": 0, "HOF": 1}
    rows: list[dict[str, object]] = []
    train_convs: list[tuple[str, str]] = []

    for orig_split, root_dir in split_dirs.items():
        for topic_dir in sorted(d for d in root_dir.iterdir() if d.is_dir()):
            topic = _norm_hasoc_topic(topic_dir.name)
            for conv_dir in sorted(d for d in topic_dir.iterdir() if d.is_dir()):
                conv_id = conv_dir.name
                if orig_split == "train_all":
                    train_convs.append((conv_id, topic))
                data_obj = json.loads((conv_dir / "data.json").read_text(encoding="utf-8"))
                lbl_obj = json.loads((conv_dir / "labels.json").read_text(encoding="utf-8"))

                root_id = str(data_obj["tweet_id"])
                rows.append(
                    {
                        "dataset": "hasoc2021",
                        "split": orig_split,
                        "id": root_id,
                        "text": data_obj["tweet"],
                        "hate": label_map[lbl_obj[root_id]],
                        "label_original": lbl_obj[root_id],
                        "conv_id": conv_id,
                        "topic": topic,
                        "level": "parent",
                        "parent_id": "",
                    }
                )
                for cm in data_obj.get("comments", []):
                    cid = str(cm["tweet_id"])
                    rows.append(
                        {
                            "dataset": "hasoc2021",
                            "split": orig_split,
                            "id": cid,
                            "text": cm["tweet"],
                            "hate": label_map[lbl_obj[cid]],
                            "label_original": lbl_obj[cid],
                            "conv_id": conv_id,
                            "topic": topic,
                            "level": "comment",
                            "parent_id": root_id,
                        }
                    )
                    for rp in cm.get("replies", []):
                        rid = str(rp["tweet_id"])
                        rows.append(
                            {
                                "dataset": "hasoc2021",
                                "split": orig_split,
                                "id": rid,
                                "text": rp["tweet"],
                                "hate": label_map[lbl_obj[rid]],
                                "label_original": lbl_obj[rid],
                                "conv_id": conv_id,
                                "topic": topic,
                                "level": "reply",
                                "parent_id": cid,
                            }
                        )

    conv_df = pd.DataFrame(train_convs, columns=["conv_id", "topic"])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_idx, val_idx = next(splitter.split(conv_df["conv_id"], conv_df["topic"]))
    val_convs = set(conv_df.iloc[val_idx]["conv_id"])

    df = pd.DataFrame(rows)
    is_train_pool = df["split"] == "train_all"
    df.loc[is_train_pool & df["conv_id"].isin(val_convs), "split"] = "val"
    df.loc[is_train_pool & ~df["conv_id"].isin(val_convs), "split"] = "train"
    print(
        f"[hasoc2021] convs: train={len(train_idx)}, val={len(val_idx)}, "
        f"test={df[df['split'] == 'test']['conv_id'].nunique()} | "
        f"rows={df['split'].value_counts().to_dict()}"
    )
    return df


def load_indohatespeech(base_dir: pathlib.Path, seed: int) -> pd.DataFrame:
    """Load Indo-HateSpeech via stdlib xlsx parser, clean labels, drop blanks, and make grouped 70/15/15 split."""
    xlsx_path = base_dir / "Indo-HateSpeech" / "Indo-HateSpeech_Dataset.xlsx"
    _, raw_rows = read_xlsx_rows(xlsx_path)
    hdr = raw_rows[0]
    lbl_idx = hdr.index("Label")
    cmt_idx = hdr.index("Comment")

    # Per Indo-HateSpeech/Readme.pdf: HS0="No Hateful", HS1="Hateful", HSN="Extreme Hateful" (toxicity -> 1).
    label_map = {"HS0": 0, "HS1": 1, "HSN": 1}

    records: list[dict[str, object]] = []
    dropped_blanks: Counter[str] = Counter()
    for i, r in enumerate(raw_rows[1:], start=1):
        raw_lbl = (r[lbl_idx] if lbl_idx < len(r) else "").strip().strip("'")
        cmt = r[cmt_idx] if cmt_idx < len(r) else ""
        if not str(cmt).strip():
            dropped_blanks[raw_lbl] += 1
            continue
        if raw_lbl not in label_map:
            raise ValueError(f"Unexpected Indo-HateSpeech label: {raw_lbl!r}")
        row_id = f"indo_{i:05d}"
        norm = normalize_for_dedup(cmt)
        records.append(
            {
                "dataset": "indohatespeech",
                "split": "",
                "id": row_id,
                "text": cmt,
                "hate": label_map[raw_lbl],
                "label_original": raw_lbl,
                "_group": norm if norm else f"__empty_norm_{row_id}",
            }
        )

    df = pd.DataFrame(records)
    print(f"[indohatespeech] dropped blank comments={dict(dropped_blanks)}, usable rows={len(df)}")

    # Group by normalized text so identical normalized comments stay in a single split.
    grp_df = (
        df.groupby("_group", sort=True)["hate"]
        .mean()
        .ge(0.5)
        .astype(int)
        .reset_index()
        .rename(columns={"hate": "grp_hate"})
    )
    train_g, temp_g = train_test_split(
        grp_df, test_size=0.30, stratify=grp_df["grp_hate"], random_state=seed
    )
    val_g, test_g = train_test_split(
        temp_g, test_size=0.50, stratify=temp_g["grp_hate"], random_state=seed
    )
    grp_split = {}
    for g in train_g["_group"]:
        grp_split[g] = "train"
    for g in val_g["_group"]:
        grp_split[g] = "val"
    for g in test_g["_group"]:
        grp_split[g] = "test"

    df["split"] = df["_group"].map(grp_split)
    df = df.drop(columns=["_group"])
    print(f"[indohatespeech] grouped 70/15/15 rows={df['split'].value_counts().to_dict()}")
    return df


def _assign_grouped_splits(df: pd.DataFrame, group_col: str, strat_col: str, seed: int) -> pd.Series:
    """Assign deterministic grouped 70/15/15 train/val/test splits stratified by majority group label."""
    grp_df = (
        df.groupby(group_col, sort=True)[strat_col]
        .agg(lambda s: s.value_counts().index[0])
        .reset_index()
        .rename(columns={strat_col: "_strat"})
    )
    train_g, temp_g = train_test_split(
        grp_df, test_size=0.30, stratify=grp_df["_strat"], random_state=seed
    )
    val_g, test_g = train_test_split(
        temp_g, test_size=0.50, stratify=temp_g["_strat"], random_state=seed
    )
    grp_split = {g: "train" for g in train_g[group_col]}
    grp_split.update({g: "val" for g in val_g[group_col]})
    grp_split.update({g: "test" for g in test_g[group_col]})
    return df[group_col].map(grp_split)


def load_srivastava(csv_path: pathlib.Path, seed: int) -> pd.DataFrame:
    """Load Srivastava et al. Hate_speech_dataset.csv, drop blank/#NAME? rows, and split 70/15/15."""
    df_raw = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    label_map = {
        "0": (0, "english"),
        "1": (1, "english"),
        "2": (0, "hinglish"),
        "3": (1, "hinglish"),
        "4": (0, "hindi"),
        "5": (1, "hindi"),
    }

    records: list[dict[str, object]] = []
    dropped: Counter[str] = Counter()
    for i, r in enumerate(df_raw.itertuples(index=False), start=1):
        cmt = str(r.comment)
        raw_lbl = str(r.label).strip()
        if not raw_lbl:
            dropped["blank_label"] += 1
            continue
        if not cmt.strip():
            dropped["empty_comment"] += 1
            continue
        if cmt.strip() == "#NAME?":
            dropped["hash_name_error"] += 1
            continue
        if raw_lbl not in label_map:
            raise ValueError(f"Unexpected Hate_speech_dataset label: {raw_lbl!r}")
        hate_val, lang_src = label_map[raw_lbl]
        row_id = f"srivastava_{i:05d}"
        norm = normalize_for_dedup(cmt)
        records.append(
            {
                "dataset": "srivastava",
                "split": "",
                "id": row_id,
                "text": cmt,
                "hate": hate_val,
                "label_original": raw_lbl,
                "lang_source": lang_src,
                "_group": norm if norm else f"__empty_norm_{row_id}",
                "_strat": f"{hate_val}_{lang_src}",
            }
        )

    df = pd.DataFrame(records)
    print(f"[srivastava] parsed={len(df_raw)}, dropped={dict(dropped)}, usable={len(df)}")
    df["split"] = _assign_grouped_splits(df, "_group", "_strat", seed=seed)
    df = df.drop(columns=["_group", "_strat"])
    print(f"[srivastava] grouped 70/15/15 rows={df['split'].value_counts().to_dict()}")
    return df


def load_thar(csv_path: pathlib.Path, seed: int) -> pd.DataFrame:
    """Load THAR-Dataset.csv with task-specific schema (subtask1/subtask2) and grouped 70/15/15 split."""
    df_raw = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    valid_s1 = {"AntiReligion", "Non-AntiReligion"}
    valid_s2 = {"None", "Islam", "Hinduism", "Christianity"}

    records: list[dict[str, object]] = []
    for r in df_raw.itertuples(index=False):
        row_id = str(r.Identifier).strip()
        cmt = str(r.Comment)
        raw_s1 = str(r.SubTask1)
        raw_s2 = str(r.SubTask2)
        s1 = raw_s1.strip()
        s2 = raw_s2.strip()
        if s1 not in valid_s1 or s2 not in valid_s2:
            raise ValueError(f"Unexpected THAR labels: SubTask1={raw_s1!r}, SubTask2={raw_s2!r}")
        if not row_id or not cmt.strip():
            raise ValueError(f"Empty THAR Identifier or Comment at id={row_id!r}")
        norm = normalize_for_dedup(cmt)
        records.append(
            {
                "dataset": "thar",
                "split": "",
                "id": row_id,
                "text": cmt,
                "subtask1": s1,
                "subtask2": s2,
                "label_original": f"{raw_s1}|{raw_s2}",
                "_group": norm if norm else f"__empty_norm_{row_id}",
            }
        )

    df = pd.DataFrame(records)
    df["split"] = _assign_grouped_splits(df, "_group", "subtask2", seed=seed)
    df = df.drop(columns=["_group"])
    print(f"[thar] parsed={len(df_raw)}, grouped 70/15/15 rows={df['split'].value_counts().to_dict()}")
    return df


def build_flags(df: pd.DataFrame, hindi_words: set[str]) -> pd.DataFrame:
    """Compute derived text, script, lang_flag, duplicate, and label_conflict flags keyed by (id, split)."""
    norms = df["text"].map(normalize_for_dedup)
    non_empty = norms != ""
    label_col = "hate" if "hate" in df.columns else "subtask1"

    sub = pd.DataFrame(
        {
            "norm": norms[non_empty],
            "split": df.loc[non_empty, "split"],
            "lbl": df.loc[non_empty, label_col],
        }
    )
    split_counts = sub.groupby(["split", "norm"]).size().to_dict()
    norm_splits = sub.groupby("norm")["split"].nunique()
    norm_labels = sub.groupby("norm")["lbl"].nunique()

    multi_split_norms = set(norm_splits[norm_splits > 1].index)
    conflict_norms = set(norm_labels[norm_labels > 1].index)

    flag_rows: list[dict[str, object]] = []
    for row_id, split, text, norm in zip(df["id"], df["split"], df["text"], norms):
        flags = compute_text_flags(text, hindi_words)
        if norm:
            dup_in_split = split_counts.get((split, norm), 0) > 1
            dup_in_other = norm in multi_split_norms
            label_conflict = norm in conflict_norms
        else:
            dup_in_split = False
            dup_in_other = False
            label_conflict = False

        flag_rows.append(
            {
                "id": row_id,
                "split": split,
                **flags,
                "dup_in_split": dup_in_split,
                "dup_in_other_split": dup_in_other,
                "label_conflict": label_conflict,
            }
        )
    return pd.DataFrame(flag_rows)


def _target_outputs(datasets: list[str]) -> list[pathlib.Path]:
    """List all files that build.py writes for the requested datasets."""
    targets: list[pathlib.Path] = []
    for ds in datasets:
        targets.append(SPLITS_DIR / f"{ds}_splits.csv")
        targets.append(PROCESSED_DIR / f"{ds}_flags.csv")
        for sp in ["train", "val", "test"]:
            targets.append(PROCESSED_DIR / f"{ds}_{sp}.csv")
    return targets


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Build processed datasets, splits, and flags.")
    parser.add_argument("--all", action="store_true", help="Build the 4 core toxicity datasets.")
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Comma-separated dataset keys to build (e.g. srivastava,thar).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing split/processed files.")
    args = parser.parse_args()
    if not args.all and not args.datasets:
        parser.error("Pass --all or --datasets <keys> to build datasets.")

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    paths_cfg = yaml.safe_load(PATHS_PATH.read_text(encoding="utf-8"))["datasets"]
    seed = int(cfg["seeds"][0])
    set_seed(seed)

    loaders = {
        "hifox": lambda p: load_hifox(p),
        "prism": lambda p: load_prism(p),
        "hasoc2021": lambda p: load_hasoc(p, seed=seed),
        "indohatespeech": lambda p: load_indohatespeech(p, seed=seed),
        "srivastava": lambda p: load_srivastava(p, seed=seed),
        "thar": lambda p: load_thar(p, seed=seed),
    }

    if args.datasets:
        ds_names = [d.strip() for d in args.datasets.split(",") if d.strip()]
        invalid = [d for d in ds_names if d not in loaders]
        if invalid:
            raise ValueError(f"Unknown dataset keys: {invalid}. Valid: {list(loaders.keys())}")
    else:
        ds_names = ["hifox", "prism", "hasoc2021", "indohatespeech"]

    existing = [p for p in _target_outputs(ds_names) if p.exists()]
    if existing and not args.force:
        raise FileExistsError(
            f"Refusing to overwrite {len(existing)} existing output files (pass --force): "
            f"{existing[0].relative_to(ROOT).as_posix()} ..."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    hindi_words = load_word_list(WORDS_PATH)

    for ds in ds_names:
        df = loaders[ds](ROOT / paths_cfg[ds])
        df = df[DATASET_COLS[ds]]

        # Save split assignments once
        split_cols = ["id", "split"] + (["conv_id"] if ds == "hasoc2021" else [])
        df[split_cols].to_csv(SPLITS_DIR / f"{ds}_splits.csv", index=False, encoding="utf-8")

        # Save per-split processed CSVs
        for sp in ["train", "val", "test"]:
            sub = df[df["split"] == sp]
            sub.to_csv(PROCESSED_DIR / f"{ds}_{sp}.csv", index=False, encoding="utf-8")

        # Save derived flags file keyed by (id, split)
        flags_df = build_flags(df, hindi_words)
        flags_df.to_csv(PROCESSED_DIR / f"{ds}_flags.csv", index=False, encoding="utf-8")
        print(f"[{ds}] wrote splits, processed CSVs, and flags ({len(flags_df)} rows).")


if __name__ == "__main__":
    main()
