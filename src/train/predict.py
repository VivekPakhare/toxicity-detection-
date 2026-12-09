"""Generate prediction CSVs matching the evaluation contract from a saved checkpoint.

Run examples:
    python -m src.train.predict --ckpt models/mbert__clean__13 --all
    python -m src.train.predict --ckpt models/mbert__clean__13 --testsets hifox-val-clean hifox-val-leet-medium
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.train.models import load_checkpoint

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_CSV = ROOT / "data" / "eval" / "testset_manifest.csv"
DEFAULT_PREDS_DIR = ROOT / "results" / "preds"
REQ_COLS = ["id", "prob_hate", "pred", "label"]


def predict_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Return predicted prob_hate (N,) deterministically in eval mode."""
    model.eval()
    loader = DataLoader(texts, batch_size=batch_size, shuffle=False)
    probs_all: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for batch_texts in loader:
            enc = tokenizer(
                list(batch_texts),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in enc.items()}
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model(**inputs)
            else:
                out = model(**inputs)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            probs_all.append(probs)
    return np.concatenate(probs_all) if probs_all else np.array([], dtype=float)


def validate_pred_df(df: pd.DataFrame, expected_ids: list[str], expected_labels: list[int]) -> None:
    """Validate prediction CSV schema, ID alignment, labels, probabilities, and binary preds."""
    if list(df.columns) != REQ_COLS:
        raise ValueError(f"Invalid prediction columns: {list(df.columns)} != {REQ_COLS}")
    if len(df) != len(expected_ids):
        raise ValueError(f"Row count mismatch: {len(df)} != {len(expected_ids)}")
    if df["id"].astype(str).tolist() != [str(x) for x in expected_ids]:
        raise ValueError("ID alignment mismatch between manifest source and predictions.")
    if df["label"].astype(int).tolist() != [int(x) for x in expected_labels]:
        raise ValueError("Ground-truth label mismatch between manifest source and predictions.")
    probs = df["prob_hate"].to_numpy(dtype=float)
    if np.any(np.isnan(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("Invalid prob_hate values outside [0.0, 1.0] or NaN.")
    preds = set(df["pred"].astype(int).unique().tolist())
    if not preds.issubset({0, 1}):
        raise ValueError(f"Invalid pred values: {preds}")


def predict_manifest(
    ckpt_dir: pathlib.Path,
    preds_dir: pathlib.Path = DEFAULT_PREDS_DIR,
    testsets: list[str] | None = None,
    normalizer: str = "none",
    batch_size: int = 32,
    threshold: float | None = None,
    max_rows: int | None = None,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Run checkpoint predictions across selected or all manifest testsets."""
    if normalizer not in {"none", "rule"}:
        raise ValueError(f"Invalid normalizer {normalizer!r}; expected 'none' or 'rule'.")

    train_meta = json.loads((ckpt_dir / "train_meta.json").read_text(encoding="utf-8"))
    short_name = str(train_meta["model"])
    training = str(train_meta["training"])
    seed = int(train_meta["seed"])
    eff_thresh = float(threshold if threshold is not None else train_meta.get("threshold", 0.5))
    max_length = int(train_meta.get("max_length", 128))

    manifest = pd.read_csv(MANIFEST_CSV, encoding="utf-8")
    if testsets:
        wanted = set(testsets)
        unknown = wanted - set(manifest["testset"])
        if unknown:
            raise ValueError(f"Unknown testsets not in manifest: {sorted(unknown)}")
        manifest = manifest[manifest["testset"].isin(wanted)].copy()

    preds_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = load_checkpoint(ckpt_dir, device=device)

    t0 = time.perf_counter()
    rows_predicted = 0
    files_written = 0
    files_skipped = 0

    for r in manifest.itertuples():
        out_name = f"{short_name}__{training}__{normalizer}__{seed}__{r.testset}.csv"
        out_path = preds_dir / out_name
        src_df = pd.read_csv(ROOT / r.path, encoding="utf-8", dtype={"id": str}, keep_default_na=False)
        if max_rows is not None and max_rows < len(src_df):
            src_df = src_df.head(max_rows).copy()

        expected_ids = src_df["id"].astype(str).tolist()
        expected_labels = src_df["hate"].astype(int).tolist()

        if skip_existing and out_path.exists():
            try:
                existing = pd.read_csv(out_path, encoding="utf-8", dtype={"id": str})
                validate_pred_df(existing, expected_ids, expected_labels)
                files_skipped += 1
                continue
            except Exception:
                pass

        text_col = "text_noisy" if "text_noisy" in src_df.columns else "text"
        probs = predict_texts(
            model=model,
            tokenizer=tokenizer,
            texts=src_df[text_col].astype(str).tolist(),
            max_length=max_length,
            batch_size=batch_size,
            device=device,
        )
        preds = (probs >= eff_thresh).astype(int)
        pred_df = pd.DataFrame(
            {
                "id": expected_ids,
                "prob_hate": np.round(probs, 6),
                "pred": preds,
                "label": expected_labels,
            }
        )
        validate_pred_df(pred_df, expected_ids, expected_labels)
        pred_df.to_csv(out_path, index=False, encoding="utf-8")
        files_written += 1
        rows_predicted += len(pred_df)

    elapsed = round(time.perf_counter() - t0, 2)
    throughput = round(rows_predicted / elapsed, 2) if elapsed > 0 and rows_predicted > 0 else 0.0
    return {
        "model": short_name,
        "training": training,
        "seed": seed,
        "files_written": files_written,
        "files_skipped": files_skipped,
        "rows_predicted": rows_predicted,
        "elapsed_seconds": elapsed,
        "rows_per_second": throughput,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Generate contract-compliant predictions from a checkpoint.")
    parser.add_argument("--ckpt", type=pathlib.Path, required=True)
    parser.add_argument("--preds-dir", type=pathlib.Path, default=DEFAULT_PREDS_DIR)
    parser.add_argument("--all", action="store_true", help="Predict all 130 manifest testsets.")
    parser.add_argument("--testsets", nargs="*", default=None, help="Specific manifest testset names.")
    parser.add_argument("--normalizer", default="none", choices=["none", "rule"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--no-skip", action="store_true", help="Overwrite existing valid prediction files.")
    args = parser.parse_args()

    if not args.all and not args.testsets:
        parser.error("Pass --all or --testsets <name> ...")

    stats = predict_manifest(
        ckpt_dir=args.ckpt,
        preds_dir=args.preds_dir,
        testsets=None if args.all else args.testsets,
        normalizer=args.normalizer,
        batch_size=args.batch_size,
        threshold=args.threshold,
        max_rows=args.max_rows,
        skip_existing=not args.no_skip,
    )
    print(f"Prediction summary: {stats}")


if __name__ == "__main__":
    main()
