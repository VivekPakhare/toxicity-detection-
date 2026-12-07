"""Evaluate prediction files against the manifest, computing metrics, tables, and charts.

Run with:
    python -m src.eval.run --preds results/preds --out results/eval
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval.metrics import compute_recovery, evaluate_pair

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_CSV = ROOT / "data" / "eval" / "testset_manifest.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

VALID_TRAINING = {"clean", "augA", "augAll"}
VALID_NORMALIZERS = {"none", "rule"}
SUBSETS = ["all", "changed", "roman", "roman_changed"]
REQ_PRED_COLS = {"id", "prob_hate", "pred", "label"}


def parse_pred_filename(path: pathlib.Path, valid_testsets: set[str]) -> tuple[str, str, str, int, str] | None:
    """Parse `{model}__{training}__{normalizer}__{seed}__{testset}.csv` or return None if invalid."""
    if path.suffix.lower() != ".csv":
        return None
    parts = path.stem.split("__")
    if len(parts) != 5:
        return None
    model, training, normalizer, seed_str, testset = parts
    if not model or training not in VALID_TRAINING or normalizer not in VALID_NORMALIZERS:
        return None
    if not seed_str.isdigit() or testset not in valid_testsets:
        return None
    return model, training, normalizer, int(seed_str), testset


def _load_subset_metadata(manifest_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load `changed` and `is_roman` masks keyed by `id` for every manifest testset."""
    flags_cache: dict[str, pd.DataFrame] = {}
    for ds in manifest_df["dataset"].unique():
        fl = pd.read_csv(
            PROCESSED_DIR / f"{ds}_flags.csv",
            encoding="utf-8",
            usecols=["id", "split", "lang_flag"],
            dtype={"id": str},
        )
        fl["is_roman"] = fl["lang_flag"].isin(["roman_hinglish", "roman_ambiguous"])
        flags_cache[ds] = fl

    meta: dict[str, pd.DataFrame] = {}
    for r in manifest_df.itertuples():
        ds_flags = flags_cache[r.dataset]
        fl_sp = ds_flags[ds_flags["split"] == r.split][["id", "is_roman"]]
        if r.noise_type == "clean":
            df = pd.read_csv(ROOT / r.path, encoding="utf-8", usecols=["id"], dtype={"id": str})
            df["changed"] = 0
        else:
            df = pd.read_csv(ROOT / r.path, encoding="utf-8", usecols=["id", "changed"], dtype={"id": str})
        merged = df.merge(fl_sp, on="id", how="left", validate="one_to_one")
        merged["is_roman"] = merged["is_roman"].fillna(False).astype(bool)
        meta[r.testset] = merged
    return meta


def _add_recovery(long_df: pd.DataFrame) -> pd.DataFrame:
    """Attach recovery = (F1_fix - F1_noisy_base) / (F1_clean_base - F1_noisy_base) per row."""
    base = long_df[(long_df["training"] == "clean") & (long_df["normalizer"] == "none")]
    base_map = {
        (r.model, int(r.seed), r.testset, r.subset): float(r.macro_f1)
        for r in base.itertuples()
    }
    rec_vals: list[float] = []
    for r in long_df.itertuples():
        if r.training == "clean" and r.normalizer == "none":
            rec_vals.append(float("nan"))
            continue
        clean_ts = f"{r.dataset}-{r.split}-clean"
        f1_noisy_base = base_map.get((r.model, int(r.seed), r.testset, r.subset), float("nan"))
        f1_clean_base = base_map.get((r.model, int(r.seed), clean_ts, r.subset), float("nan"))
        if np.isnan(f1_noisy_base) or np.isnan(f1_clean_base):
            rec_vals.append(float("nan"))
        else:
            rec_vals.append(compute_recovery(float(r.macro_f1), f1_noisy_base, f1_clean_base))
    out = long_df.copy()
    out["recovery"] = rec_vals
    return out


def _aggregate_over_seeds(long_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and std across seeds for every metric column."""
    group_cols = ["model", "training", "normalizer", "testset", "dataset", "split", "noise_type", "level", "subset"]
    metric_cols = [
        "n",
        "macro_f1",
        "clean_macro_f1",
        "f1_hate",
        "precision_hate",
        "recall_hate",
        "accuracy",
        "drop_abs",
        "drop_rel",
        "drop_ci_low",
        "drop_ci_high",
        "flip_rate",
        "flip_hate_to_non",
        "flip_non_to_hate",
        "pred_hate_rate_shift_true1",
        "pred_hate_rate_shift_true0",
        "recovery",
        "mcnemar_exact_p",
        "mcnemar_chi2_p",
    ]
    agg = long_df.groupby(group_cols, sort=False, dropna=False)
    res = agg["seed"].count().rename("n_seeds").reset_index()
    for col in metric_cols:
        means = agg[col].mean().values
        stds = agg[col].std(ddof=1).fillna(0.0).values
        res[f"{col}_mean"] = means
        res[f"{col}_std"] = stds
    return res


def _plot_figures(agg_df: pd.DataFrame, fig_dir: pathlib.Path) -> None:
    """Generate drop bars, model-by-noise heatmap, and low/medium/high degradation lines."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sub = agg_df[(agg_df["dataset"] == "hifox") & (agg_df["split"] == "test") & (agg_df["noise_type"] != "clean")].copy()
    if sub.empty:
        return

    # Use `changed` subset for masking (only ~14% changed) and `all` for other noise types
    use_df = sub[((sub["noise_type"] == "masking") & (sub["subset"] == "changed")) | ((sub["noise_type"] != "masking") & (sub["subset"] == "all"))].copy()
    if use_df.empty:
        use_df = sub[sub["subset"] == "all"].copy()

    # 1. Bars of drop per noise type (at level=medium across model+training configs)
    med = use_df[use_df["level"] == "medium"].copy()
    if not med.empty:
        med["config"] = med["model"] + "_" + med["training"]
        piv = med.pivot_table(index="noise_type", columns="config", values="drop_abs_mean", aggfunc="mean")
        ax = piv.plot(kind="bar", figsize=(12, 5))
        ax.set_title("HiFoX Test Macro-F1 Drop at Medium Noise (Masking on changed; others on all)")
        ax.set_ylabel("Macro-F1 Drop (clean - noisy)")
        ax.set_xlabel("Noise Type")
        ax.axhline(0.0, color="black", linewidth=0.8)
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "drop_by_noise_type.png", dpi=150)
        plt.close()

        # 2. Model x Noise-Type Heatmap (level=medium)
        fig, ax = plt.subplots(figsize=(12, 5))
        vals = piv.T.values
        im = ax.imshow(vals, aspect="auto", cmap="YlOrRd")
        ax.set_yticks(range(len(piv.columns)))
        ax.set_yticklabels(piv.columns)
        ax.set_xticks(range(len(piv.index)))
        ax.set_xticklabels(piv.index, rotation=35, ha="right")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if not np.isnan(vals[i, j]):
                    ax.text(j, i, f"{vals[i, j]:.3f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, label="Macro-F1 Drop")
        ax.set_title("Model/Regime x Noise Type Macro-F1 Drop Heatmap (HiFoX Test, Medium)")
        plt.tight_layout()
        plt.savefig(fig_dir / "model_by_noise_heatmap.png", dpi=150)
        plt.close()

    # 3. Lines over low / medium / high for clean baseline models on HiFoX test
    base = use_df[(use_df["training"] == "clean") & (use_df["normalizer"] == "none")].copy()
    if not base.empty:
        lvl_order = ["low", "medium", "high"]
        models = sorted(base["model"].unique())
        fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.5), sharey=True)
        if len(models) == 1:
            axes = [axes]
        for ax, mod in zip(axes, models):
            msub = base[base["model"] == mod]
            for nt, grp in msub.groupby("noise_type"):
                g = grp.set_index("level").reindex(lvl_order)
                ax.plot(lvl_order, g["drop_abs_mean"].values, marker="o", label=nt)
            ax.set_title(f"{mod} (clean training)")
            ax.set_xlabel("Severity Level")
            ax.set_ylabel("Macro-F1 Drop")
            ax.grid(True, alpha=0.3)
        axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(fig_dir / "drop_by_level_lines.png", dpi=150)
        plt.close()


def _write_markdown_tables(agg_df: pd.DataFrame, out_path: pathlib.Path, skipped: list[str]) -> None:
    """Write concise summary markdown tables to results/eval/summary_tables.md."""
    lines = ["# Evaluation Summary Tables", ""]
    if skipped:
        lines.append(f"- **Skipped files ({len(skipped)})**: {', '.join(skipped)}")
        lines.append("")

    clean_rows = agg_df[(agg_df["noise_type"] == "clean") & (agg_df["subset"].isin(["all", "roman"]))]
    lines.extend(["## Clean Macro-F1", "", "| Model | Training | Dataset | Split | Subset | n | Macro-F1 |", "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |"])
    for r in clean_rows.itertuples():
        lines.append(f"| {r.model} | {r.training} | {r.dataset} | {r.split} | {r.subset} | {int(r.n_mean)} | {r.macro_f1_mean:.4f} |")

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_eval(preds_dir: pathlib.Path, out_dir: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Scan prediction files, compute paired metrics, aggregate over seeds, and save outputs."""
    manifest = pd.read_csv(MANIFEST_CSV, encoding="utf-8")
    manifest_map = {r.testset: r for r in manifest.itertuples()}
    valid_testsets = set(manifest_map.keys())
    subset_meta = _load_subset_metadata(manifest)

    parsed_files: dict[tuple[str, str, str, int, str], pathlib.Path] = {}
    skipped: list[str] = []
    for p in sorted(preds_dir.iterdir()):
        if not p.is_file():
            continue
        parsed = parse_pred_filename(p, valid_testsets)
        if parsed is None:
            skipped.append(p.name)
            continue
        parsed_files[parsed] = p

    # Cache loaded prediction dataframes keyed by file key
    preds_cache: dict[tuple[str, str, str, int, str], pd.DataFrame] = {}
    for key, p in parsed_files.items():
        df = pd.read_csv(p, encoding="utf-8", dtype={"id": str})
        if not REQ_PRED_COLS.issubset(df.columns):
            skipped.append(f"{p.name} (missing columns)")
            continue
        preds_cache[key] = df

    long_rows: list[dict[str, object]] = []
    for (model, training, norm, seed, testset), pred_df in preds_cache.items():
        m_row = manifest_map[testset]
        clean_ts = f"{m_row.dataset}-{m_row.split}-clean"
        clean_key = (model, training, norm, seed, clean_ts)
        if clean_key not in preds_cache:
            skipped.append(f"{parsed_files[(model, training, norm, seed, testset)].name} (no matching clean {clean_ts})")
            continue
        clean_df = preds_cache[clean_key]

        joined = pred_df.merge(
            clean_df[["id", "pred"]].rename(columns={"pred": "pred_clean"}),
            on="id",
            how="inner",
            validate="one_to_one",
        ).merge(subset_meta[testset], on="id", how="inner", validate="one_to_one")

        if len(joined) != len(pred_df):
            raise ValueError(f"ID alignment mismatch in {testset} for {model}/{training}/{seed}")

        subset_masks = {
            "all": np.ones(len(joined), dtype=bool),
            "changed": joined["changed"].to_numpy() == 1,
            "roman": joined["is_roman"].to_numpy(),
            "roman_changed": (joined["changed"].to_numpy() == 1) & joined["is_roman"].to_numpy(),
        }
        y_all = joined["label"].to_numpy(dtype=int)
        pn_all = joined["pred"].to_numpy(dtype=int)
        pc_all = joined["pred_clean"].to_numpy(dtype=int)

        for subset_name in SUBSETS:
            mask = subset_masks[subset_name]
            if not np.any(mask):
                continue
            metrics = evaluate_pair(y_all[mask], pn_all[mask], pc_all[mask], n_boot=1000, boot_seed=2026)
            long_rows.append(
                {
                    "model": model,
                    "training": training,
                    "normalizer": norm,
                    "seed": seed,
                    "testset": testset,
                    "dataset": m_row.dataset,
                    "split": m_row.split,
                    "noise_type": m_row.noise_type,
                    "level": m_row.level,
                    "subset": subset_name,
                    **metrics,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    long_df = _add_recovery(pd.DataFrame(long_rows))
    agg_df = _aggregate_over_seeds(long_df)

    long_df.to_csv(out_dir / "metrics_long.csv", index=False, encoding="utf-8")
    agg_df.to_csv(out_dir / "metrics_agg.csv", index=False, encoding="utf-8")
    _write_markdown_tables(agg_df, out_dir / "summary_tables.md", skipped)
    _plot_figures(agg_df, out_dir / "figures")
    pd.DataFrame({"skipped_file": skipped}).to_csv(out_dir / "skipped_files.csv", index=False, encoding="utf-8")
    return long_df, agg_df, skipped


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Evaluate prediction files against manifest.")
    parser.add_argument("--preds", type=pathlib.Path, default=ROOT / "results" / "preds")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "eval")
    args = parser.parse_args()

    long_df, agg_df, skipped = run_eval(args.preds, args.out)
    print(f"Evaluated {len(long_df)} (file, subset) rows -> {len(agg_df)} aggregated rows.")
    print(f"Skipped files ({len(skipped)}): {skipped}")


if __name__ == "__main__":
    main()
