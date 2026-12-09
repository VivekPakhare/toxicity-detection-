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
EXISTING_DATASETS = ["hifox", "prism", "hasoc2021", "indohatespeech"]
NEW_DATASETS = ["thar", "srivastava"]
DATASET_EXTRAS = {
    "hifox": ["fake", "target", "severity"],
    "prism": ["lang"],
    "hasoc2021": ["conv_id", "topic", "level", "parent_id"],
    "indohatespeech": [],
    "thar": ["targeted_religion"],
    "srivastava": ["dataset_lang_label"],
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


def _assign_grouped_stratified_splits(df: pd.DataFrame, seed: int, ds_name: str) -> pd.DataFrame:
    """Assign 70/15/15 stratified splits grouped by `_group` (normalized text) and drop `_group`."""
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

    out = df.copy()
    out["split"] = out["_group"].map(grp_split)
    out = out.drop(columns=["_group"])
    print(f"[{ds_name}] grouped 70/15/15 rows={out['split'].value_counts().to_dict()}")
    return out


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
    return _assign_grouped_stratified_splits(df, seed=seed, ds_name="indohatespeech")


def load_thar(csv_path: pathlib.Path, seed: int) -> pd.DataFrame:
    """Load THAR-Dataset.csv (UTF-8), preserve SubTask2 as targeted_religion, and build grouped 70/15/15 split."""
    raw = pd.read_csv(csv_path, encoding="utf-8", dtype=str, keep_default_na=False)
    label_map = {"Non-AntiReligion": 0, "AntiReligion": 1}

    records: list[dict[str, object]] = []
    dropped = 0
    for r in raw.itertuples(index=False):
        row_id = str(r.Identifier).strip()
        sub1 = str(r.SubTask1).strip()
        sub2 = str(r.SubTask2).strip()  # Normalize trailing space in 'Christianity '
        cmt = str(r.Comment)
        if not cmt.strip():
            dropped += 1
            continue
        if sub1 not in label_map:
            raise ValueError(f"Unexpected THAR SubTask1 label: {sub1!r}")
        norm = normalize_for_dedup(cmt)
        records.append(
            {
                "dataset": "thar",
                "split": "",
                "id": row_id,
                "text": cmt,
                "hate": label_map[sub1],
                "label_original": sub1,
                "targeted_religion": sub2,
                "_group": norm if norm else f"__empty_norm_{row_id}",
            }
        )

    df = pd.DataFrame(records)
    print(f"[thar] raw={len(raw)}, dropped_empty={dropped}, usable={len(df)}")
    return _assign_grouped_stratified_splits(df, seed=seed, ds_name="thar")


def load_srivastava(csv_path: pathlib.Path, seed: int) -> pd.DataFrame:
    """Load Hate_speech_dataset.csv (Srivastava et al. 2021), drop missing/empty rows, and build grouped 70/15/15 split."""
    raw = pd.read_csv(csv_path, encoding="utf-8", dtype=str, keep_default_na=False)
    # Per Srivastava et al. (2021): 0=EN non-hate, 1=EN hate, 2=Hinglish non-hate, 3=Hinglish hate, 4=HI non-hate, 5=HI hate.
    label_map = {
        "0": (0, "english"),
        "1": (1, "english"),
        "2": (0, "hinglish"),
        "3": (1, "hinglish"),
        "4": (0, "hindi"),
        "5": (1, "hindi"),
    }

    records: list[dict[str, object]] = []
    dropped_unlabeled = 0
    dropped_empty = 0
    for i, r in enumerate(raw.itertuples(index=False), start=1):
        lbl = str(r.label).strip()
        cmt = str(r.comment)
        if not lbl:
            dropped_unlabeled += 1
            continue
        if not cmt.strip():
            dropped_empty += 1
            continue
        if lbl not in label_map:
            raise ValueError(f"Unexpected Hate_speech_dataset label: {lbl!r}")
        hate_val, lang_lbl = label_map[lbl]
        row_id = f"sriv_{i:05d}"
        norm = normalize_for_dedup(cmt)
        records.append(
            {
                "dataset": "srivastava",
                "split": "",
                "id": row_id,
                "text": cmt,
                "hate": hate_val,
                "label_original": lbl,
                "dataset_lang_label": lang_lbl,
                "_group": norm if norm else f"__empty_norm_{row_id}",
            }
        )

    df = pd.DataFrame(records)
    print(
        f"[srivastava] raw={len(raw)}, dropped_unlabeled={dropped_unlabeled}, "
        f"dropped_empty_labeled={dropped_empty}, usable={len(df)}"
    )
    return _assign_grouped_stratified_splits(df, seed=seed, ds_name="srivastava")


def build_flags(df: pd.DataFrame, hindi_words: set[str]) -> pd.DataFrame:
    """Compute derived text, script, lang_flag, duplicate, and label_conflict flags keyed by (id, split)."""
    norms = df["text"].map(normalize_for_dedup)
    non_empty = norms != ""

    sub = pd.DataFrame(
        {
            "norm": norms[non_empty],
            "split": df.loc[non_empty, "split"],
            "hate": df.loc[non_empty, "hate"],
        }
    )
    split_counts = sub.groupby(["split", "norm"]).size().to_dict()
    norm_splits = sub.groupby("norm")["split"].nunique()
    norm_labels = sub.groupby("norm")["hate"].nunique()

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
    parser.add_argument("--all", action="store_true", help="Build all configured datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[*EXISTING_DATASETS, *NEW_DATASETS],
        help="Build only the specified datasets (e.g., --datasets thar srivastava).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing split/processed files for selected datasets.")
    args = parser.parse_args()
    if not args.all and not args.datasets:
        parser.error("Pass --all or --datasets <names...> to build datasets.")

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    paths_cfg = yaml.safe_load(PATHS_PATH.read_text(encoding="utf-8"))["datasets"]
    seed = int(cfg["seeds"][0])
    set_seed(seed)

    ds_names = [*EXISTING_DATASETS, *NEW_DATASETS] if args.all else list(dict.fromkeys(args.datasets))
    frozen_hit = [d for d in ds_names if d in EXISTING_DATASETS and any(p.exists() for p in _target_outputs([d]))]
    if args.force and frozen_hit:
        raise RuntimeError(
            f"Refusing to overwrite existing frozen datasets with --force: {frozen_hit}."
        )
    existing = [p for p in _target_outputs(ds_names) if p.exists()]
    if existing and not args.force:
        raise FileExistsError(
            f"Refusing to overwrite {len(existing)} existing output files (pass --force): "
            f"{existing[0].relative_to(ROOT).as_posix()} ..."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    hindi_words = load_word_list(WORDS_PATH)

    loaders = {
        "hifox": lambda p: load_hifox(p),
        "prism": lambda p: load_prism(p),
        "hasoc2021": lambda p: load_hasoc(p, seed=seed),
        "indohatespeech": lambda p: load_indohatespeech(p, seed=seed),
        "thar": lambda p: load_thar(p, seed=seed),
        "srivastava": lambda p: load_srivastava(p, seed=seed),
    }

    for ds in ds_names:
        df = loaders[ds](ROOT / paths_cfg[ds])
        cols = COMMON_COLS + DATASET_EXTRAS[ds]
        df = df[cols]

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
