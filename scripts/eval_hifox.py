"""Evaluate HiFoX prediction files by delegating to src.eval.run with a HiFoX-filtered manifest,
and export per-class F1 + confusion matrix + cross-seed summary tables.

Run with:
    python scripts/eval_hifox.py --preds results/preds_smoke --out results/eval_smoke
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.eval.run as eval_run  # noqa: E402
from src.train.finetune import compute_classification_metrics  # noqa: E402

MANIFEST_CSV = ROOT / "data" / "eval" / "testset_manifest.csv"


def evaluate_hifox_preds(preds_dir: pathlib.Path, out_dir: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Run canonical src.eval.run.run_eval on HiFoX-only testsets plus confusion matrix & per-class summary."""
    manifest = pd.read_csv(MANIFEST_CSV, encoding="utf-8")
    hifox_manifest = manifest[manifest["dataset"] == "hifox"].copy()

    orig_manifest = eval_run.MANIFEST_CSV
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_manifest = pathlib.Path(tmp) / "hifox_manifest.csv"
            hifox_manifest.to_csv(tmp_manifest, index=False, encoding="utf-8")
            eval_run.MANIFEST_CSV = tmp_manifest
            long_df, agg_df, skipped = eval_run.run_eval(preds_dir, out_dir)
    finally:
        eval_run.MANIFEST_CSV = orig_manifest

    # Export supplementary per-class F1 + confusion matrix + cross-seed mean/std report from exact pred files
    valid_ts = set(hifox_manifest["testset"])
    cls_rows: list[dict[str, object]] = []
    for p in sorted(preds_dir.glob("*.csv")):
        parsed = eval_run.parse_pred_filename(p, valid_ts)
        if parsed is None:
            continue
        model, training, normalizer, seed, testset = parsed
        df = pd.read_csv(p, encoding="utf-8", dtype={"id": str})
        if not {"id", "prob_hate", "pred", "label"}.issubset(df.columns):
            continue
        m = compute_classification_metrics(df["label"].to_numpy(dtype=int), df["pred"].to_numpy(dtype=int))
        tn, fp, fn, tp = (
            m["confusion_matrix"][0][0],
            m["confusion_matrix"][0][1],
            m["confusion_matrix"][1][0],
            m["confusion_matrix"][1][1],
        )
        cls_rows.append(
            {
                "model": model,
                "training": training,
                "normalizer": normalizer,
                "seed": seed,
                "testset": testset,
                "n": len(df),
                "accuracy": round(m["accuracy"], 6),
                "precision_hate": round(m["precision_hate"], 6),
                "recall_hate": round(m["recall_hate"], 6),
                "macro_f1": round(m["macro_f1"], 6),
                "f1_non_hate": round(m["f1_non_hate"], 6),
                "f1_hate": round(m["f1_hate"], 6),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

    if cls_rows:
        cls_df = pd.DataFrame(cls_rows)
        cls_df.to_csv(out_dir / "classification_details.csv", index=False, encoding="utf-8")
        seed_grp = cls_df.groupby(["model", "training", "normalizer", "testset"], sort=False)
        metrics_to_agg = ["accuracy", "precision_hate", "recall_hate", "macro_f1", "f1_non_hate", "f1_hate"]
        summary_df = seed_grp["seed"].count().rename("n_seeds").reset_index()
        for col in metrics_to_agg:
            summary_df[f"{col}_mean"] = seed_grp[col].mean().values.round(6)
            summary_df[f"{col}_std"] = seed_grp[col].std(ddof=1).fillna(0.0).values.round(6)
        summary_df.to_csv(out_dir / "classification_seed_summary.csv", index=False, encoding="utf-8")

    return long_df, agg_df, skipped


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Evaluate HiFoX predictions using src.eval.run harness.")
    parser.add_argument("--preds", type=pathlib.Path, default=ROOT / "results" / "preds")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "eval_hifox")
    args = parser.parse_args()

    long_df, agg_df, skipped = evaluate_hifox_preds(args.preds, args.out)
    print(f"Evaluated {len(long_df)} (file, subset) rows -> {len(agg_df)} aggregated rows in {args.out}")
    print(f"Skipped files ({len(skipped)}): {skipped}")


if __name__ == "__main__":
    main()
