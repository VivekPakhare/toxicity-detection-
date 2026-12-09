"""Staged neural experiment runner with checkpoint reuse, resumability, and logging.

Stages:
  Stage 1: 6 models x clean x seed 13        (6 runs)
  Stage 2: 6 models x {augA, augAll} x seed 13 (12 runs)
  Stage 3: 6 models x {clean, augA, augAll} x seeds {42, 2026} (36 runs)

Run examples:
    python -m src.train.run_stages --stage 1 --dry-run
    python -m src.train.run_stages --stage 1 --models mbert --epochs 3
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
import traceback
from typing import Any

import pandas as pd
import psutil
import torch

from src.train.finetune import train_model
from src.train.models import MODEL_REGISTRY, resolve_model_spec
from src.train.predict import predict_manifest

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_CSV = ROOT / "data" / "eval" / "testset_manifest.csv"
DEFAULT_CKPT_ROOT = ROOT / "models"
DEFAULT_PREDS_DIR = ROOT / "results" / "preds"
DEFAULT_STATE_FILE = ROOT / "results" / "train" / "stage_status.json"
DEFAULT_FAILED_FILE = ROOT / "results" / "train" / "failed_experiments.json"


def build_stage_grid(
    stage: str,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Build ordered experiment specifications for Stage 1, 2, 3, or all."""
    chosen_models = [resolve_model_spec(m)[0] for m in (models or list(MODEL_REGISTRY.keys()))]
    specs: list[dict[str, Any]] = []

    if stage in {"1", "all"}:
        s_list = seeds if seeds is not None else [13]
        for s in s_list:
            for m in chosen_models:
                specs.append({"stage": 1, "model": m, "training": "clean", "seed": s})

    if stage in {"2", "all"}:
        s_list = seeds if seeds is not None else [13]
        for s in s_list:
            for tr in ["augA", "augAll"]:
                for m in chosen_models:
                    specs.append({"stage": 2, "model": m, "training": tr, "seed": s})

    if stage in {"3", "all"}:
        s_list = seeds if seeds is not None else [42, 2026]
        for s in s_list:
            for tr in ["clean", "augA", "augAll"]:
                for m in chosen_models:
                    specs.append({"stage": 3, "model": m, "training": tr, "seed": s})

    return specs


def is_valid_checkpoint(ckpt_dir: pathlib.Path) -> bool:
    """Check whether a completed checkpoint exists with weights and metadata."""
    if not (ckpt_dir / "model_meta.json").exists() or not (ckpt_dir / "train_meta.json").exists():
        return False
    meta = json.loads((ckpt_dir / "model_meta.json").read_text(encoding="utf-8"))
    if meta.get("arch") == "byt5_encoder_mean_pool" and not (ckpt_dir / "classifier_head.pt").exists():
        return False
    has_weights = (
        (ckpt_dir / "model.safetensors").exists()
        or (ckpt_dir / "pytorch_model.bin").exists()
    )
    return has_weights


def count_existing_preds(
    model: str,
    training: str,
    seed: int,
    preds_dir: pathlib.Path,
    expected_testsets: list[str],
    normalizer: str = "none",
) -> int:
    """Count how many expected manifest prediction CSVs already exist."""
    return sum(
        1
        for ts in expected_testsets
        if (preds_dir / f"{model}__{training}__{normalizer}__{seed}__{ts}.csv").exists()
    )


def _resource_snapshot() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    snap: dict[str, Any] = {
        "ram_used_gb": round((mem.total - mem.available) / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        snap["gpu_name"] = torch.cuda.get_device_name(0)
        snap["gpu_max_mem_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
    return snap


def run_stages(
    stage: str,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
    ckpt_root: pathlib.Path = DEFAULT_CKPT_ROOT,
    preds_dir: pathlib.Path = DEFAULT_PREDS_DIR,
    state_file: pathlib.Path = DEFAULT_STATE_FILE,
    failed_file: pathlib.Path = DEFAULT_FAILED_FILE,
    epochs: int = 3,
    batch_size: int = 16,
    pred_batch_size: int = 32,
    testsets: list[str] | None = None,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    max_pred_rows: int | None = None,
    force_train: bool = False,
    force_predict: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or resume a stage experiment grid with per-run status and failure tracking."""
    ckpt_root = ckpt_root.resolve()
    preds_dir = preds_dir.resolve()
    state_file = state_file.resolve()
    failed_file = failed_file.resolve()

    manifest = pd.read_csv(MANIFEST_CSV, encoding="utf-8")
    expected_testsets = testsets if testsets else manifest["testset"].tolist()
    grid = build_stage_grid(stage=stage, models=models, seeds=seeds)

    state: dict[str, Any] = {}
    if state_file.exists():
        state = json.loads(state_file.read_text(encoding="utf-8"))
    failed: dict[str, Any] = {}
    if failed_file.exists():
        failed = json.loads(failed_file.read_text(encoding="utf-8"))

    if dry_run:
        plan_rows: list[dict[str, Any]] = []
        for spec in grid:
            key = f"{spec['model']}__{spec['training']}__{spec['seed']}"
            ckpt_ok = is_valid_checkpoint(ckpt_root / key)
            n_preds = count_existing_preds(spec["model"], spec["training"], spec["seed"], preds_dir, expected_testsets)
            plan_rows.append(
                {
                    **spec,
                    "run_key": key,
                    "checkpoint_exists": ckpt_ok,
                    "preds_existing": n_preds,
                    "preds_expected": len(expected_testsets),
                }
            )
        return {"dry_run": True, "n_runs": len(plan_rows), "runs": plan_rows}

    state_file.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    skipped = 0
    failures = 0

    for spec in grid:
        key = f"{spec['model']}__{spec['training']}__{spec['seed']}"
        ckpt_dir = ckpt_root / key
        t0 = time.perf_counter()

        ckpt_ok = is_valid_checkpoint(ckpt_dir)
        n_preds = count_existing_preds(spec["model"], spec["training"], spec["seed"], preds_dir, expected_testsets)
        if ckpt_ok and not force_train and n_preds == len(expected_testsets) and not force_predict:
            print(f"[SKIP] {key}: valid checkpoint + {n_preds}/{len(expected_testsets)} predictions exist.")
            state[key] = {
                **spec,
                "status": "completed",
                "train_action": "reused_checkpoint",
                "pred_action": "reused_predictions",
                "elapsed_seconds": 0.0,
            }
            state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
            skipped += 1
            continue

        try:
            train_action = "reused_checkpoint"
            train_meta: dict[str, Any]
            if not ckpt_ok or force_train:
                print(f"[TRAIN] {key} (stage={spec['stage']})...")
                train_meta = train_model(
                    model_name=spec["model"],
                    training=spec["training"],
                    seed=int(spec["seed"]),
                    out_dir=ckpt_dir,
                    epochs=epochs,
                    batch_size=batch_size,
                    max_train_rows=max_train_rows,
                    max_val_rows=max_val_rows,
                )
                train_action = "trained"
            else:
                print(f"[RESUME] {key}: reusing existing checkpoint at {ckpt_dir.relative_to(ROOT).as_posix()}.")
                train_meta = json.loads((ckpt_dir / "train_meta.json").read_text(encoding="utf-8"))

            print(f"[PREDICT] {key} ({len(expected_testsets)} testsets)...")
            pred_stats = predict_manifest(
                ckpt_dir=ckpt_dir,
                preds_dir=preds_dir,
                testsets=expected_testsets,
                batch_size=pred_batch_size,
                max_rows=max_pred_rows,
                skip_existing=not force_predict,
            )

            elapsed = round(time.perf_counter() - t0, 2)
            state[key] = {
                **spec,
                "status": "completed",
                "train_action": train_action,
                "best_val_macro_f1": train_meta.get("best_val_macro_f1"),
                "pred_stats": pred_stats,
                "elapsed_seconds": elapsed,
                "resources": _resource_snapshot(),
            }
            if key in failed:
                del failed[key]
            state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
            failed_file.write_text(json.dumps(failed, indent=2), encoding="utf-8")
            completed += 1
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            err_rec = {
                **spec,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "elapsed_seconds": elapsed,
                "resources": _resource_snapshot(),
            }
            state[key] = {**spec, "status": "failed", "error": err_rec["error"], "elapsed_seconds": elapsed}
            failed[key] = err_rec
            state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
            failed_file.write_text(json.dumps(failed, indent=2), encoding="utf-8")
            print(f"[FAILED] {key}: {err_rec['error']}")
            failures += 1
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {"completed": completed, "skipped": skipped, "failed": failures, "total": len(grid)}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Staged neural experiment runner with resumability.")
    parser.add_argument("--stage", required=True, choices=["1", "2", "3", "all"])
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pred-batch-size", type=int, default=32)
    parser.add_argument("--testsets", nargs="*", default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--max-pred-rows", type=int, default=None)
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-predict", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ckpt-root", type=pathlib.Path, default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--preds-dir", type=pathlib.Path, default=DEFAULT_PREDS_DIR)
    parser.add_argument("--state-file", type=pathlib.Path, default=DEFAULT_STATE_FILE)
    parser.add_argument("--failed-file", type=pathlib.Path, default=DEFAULT_FAILED_FILE)
    args = parser.parse_args()

    summary = run_stages(
        stage=args.stage,
        models=args.models,
        seeds=args.seeds,
        ckpt_root=args.ckpt_root,
        preds_dir=args.preds_dir,
        state_file=args.state_file,
        failed_file=args.failed_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pred_batch_size=args.pred_batch_size,
        testsets=args.testsets,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        max_pred_rows=args.max_pred_rows,
        force_train=args.force_train,
        force_predict=args.force_predict,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
