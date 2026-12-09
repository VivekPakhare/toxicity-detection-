"""Stage runner for P2 neural experiments aligned with configs/run_matrix.yaml.

Run with:
    python scripts/run_stage.py --stage stage1 --dry_run
    python scripts/run_stage.py --stage stage1 --models muril hingmbert mbert
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
import time

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train.finetune import checkpoint_dir_for, run_training  # noqa: E402
from src.train.modeling import resolve_model_spec  # noqa: E402
from src.train.predict import run_prediction  # noqa: E402

MATRIX_YAML = ROOT / "configs" / "run_matrix.yaml"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = yaml.safe_load(MATRIX_YAML.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Run staged HiFoX neural training & prediction loops.")
    parser.add_argument("--stage", required=True, choices=list(cfg["stages"].keys()))
    parser.add_argument("--models", nargs="*", default=None, help="Override stage model list.")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Override stage seeds.")
    parser.add_argument("--regimes", nargs="*", default=None, help="Override stage regimes.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--models_dir", type=pathlib.Path, default=ROOT / "models")
    parser.add_argument("--out_dir", type=pathlib.Path, default=ROOT / "results" / "preds")
    parser.add_argument("--log_dir", type=pathlib.Path, default=ROOT / "results" / "logs")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--delete_ckpt_after_predict", action="store_true")
    args = parser.parse_args()

    stage_cfg = cfg["stages"][args.stage]
    models = [resolve_model_spec(m).key for m in (args.models or stage_cfg["models"])]
    seeds = args.seeds or stage_cfg["seeds"]
    regimes = args.regimes or stage_cfg["regimes"]

    jobs = [(m, r, int(s)) for s in seeds for r in regimes for m in models]
    print(f"Stage={args.stage} | Total runs={len(jobs)} | models={models} | regimes={regimes} | seeds={seeds}")

    if args.dry_run:
        for i, (m, r, s) in enumerate(jobs, start=1):
            print(f"[DRY RUN {i}/{len(jobs)}] model={m} regime={r} seed={s}")
        return

    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    t_stage0 = time.perf_counter()

    for idx, (m, r, s) in enumerate(jobs, start=1):
        t0 = time.perf_counter()
        status = "ok"
        err_msg = ""
        try:
            run_training(
                model_key=m,
                training=r,
                seed=s,
                epochs=args.epochs,
                models_dir=args.models_dir,
                force=args.force,
            )
            run_prediction(
                model_key=m,
                training=r,
                seed=s,
                models_dir=args.models_dir,
                out_dir=args.out_dir,
                force=args.force,
            )
            if args.delete_ckpt_after_predict:
                ckpt = checkpoint_dir_for(args.models_dir, m, r, s)
                if ckpt.exists():
                    shutil.rmtree(ckpt)
        except Exception as exc:
            status = "failed"
            err_msg = f"{type(exc).__name__}: {exc}"
            failures.append({"model": m, "regime": r, "seed": str(s), "error": err_msg})
            print(f"[FAILED {idx}/{len(jobs)}] {m}/{r}/{s} -> {err_msg}")

        elapsed = round(time.perf_counter() - t0, 2)
        avg = (time.perf_counter() - t_stage0) / idx
        eta = round(avg * (len(jobs) - idx), 1)
        print(f"[PROGRESS {idx}/{len(jobs)}] {m}/{r}/{s} status={status} elapsed={elapsed}s ETA={eta}s")
        log_rows.append({"run": idx, "model": m, "regime": r, "seed": s, "status": status, "seconds": elapsed, "error": err_msg})

    log_path = args.log_dir / f"{args.stage}_log.csv"
    pd.DataFrame(log_rows).to_csv(log_path, index=False, encoding="utf-8")
    print(f"Stage log written to {log_path} | failures={len(failures)}")
    if failures:
        print("Failures:", failures)


if __name__ == "__main__":
    main()
