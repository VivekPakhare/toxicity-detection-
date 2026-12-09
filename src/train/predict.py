"""Run length-sorted batched inference once per checkpoint across HiFoX manifest testsets.

Run with:
    python -m src.train.predict --model muril --training clean --seed 13
    python -m src.train.predict --model muril --training clean --seed 13 --run_tag smoke --models_dir models_smoke --out_dir results/preds_smoke --testsets hifox-test-clean,hifox-test-leet-medium --max_eval_rows 200
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import DataCollatorWithPadding

from src.train.finetune import TokenizedTextDataset, checkpoint_dir_for, resolve_device
from src.train.modeling import canonical_model_keys, load_checkpoint_for_inference, resolve_model_spec
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_CSV = ROOT / "data" / "eval" / "testset_manifest.csv"
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_OUT_DIR = ROOT / "results" / "preds"


def _predict_single_df(
    model: torch.nn.Module,
    tokenizer: Any,
    df: pd.DataFrame,
    text_col: str,
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    """Run length-sorted batched inference and return `id,prob_hate,pred,label` in original row order."""
    texts = df[text_col].astype(str).tolist()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    enc = tokenizer(sorted_texts, truncation=True, max_length=max_len)
    ds = TokenizedTextDataset(enc, labels=None)
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if device.type == "cuda" else None,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator, num_workers=0)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    probs_sorted: list[float] = []

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(**inputs)
            probs = torch.softmax(out.logits.float(), dim=-1)[:, 1].cpu().tolist()
            probs_sorted.extend(float(p) for p in probs)

    probs_orig = [0.0] * len(texts)
    for sorted_idx, orig_idx in enumerate(order):
        probs_orig[orig_idx] = probs_sorted[sorted_idx]

    prob_arr = np.round(np.clip(np.asarray(probs_orig, dtype=float), 0.0, 1.0), 6)
    pred_arr = (prob_arr >= 0.5).astype(int)
    return pd.DataFrame(
        {
            "id": df["id"].astype(str).values,
            "prob_hate": prob_arr,
            "pred": pred_arr,
            "label": df["hate"].astype(int).values,
        }
    )


def run_prediction(
    model_key: str,
    training: str = "clean",
    seed: int = 13,
    normalizer: str = "none",
    datasets_filter: list[str] | None = None,
    testsets_filter: list[str] | None = None,
    max_eval_rows: int | None = None,
    batch_size: int = 64,
    max_len: int | None = None,
    device_arg: str = "auto",
    models_dir: pathlib.Path = DEFAULT_MODELS_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
    run_tag: str = "",
    force: bool = False,
) -> list[pathlib.Path]:
    """Load one saved checkpoint and export contract-compliant CSV predictions."""
    set_seed(seed)
    spec = resolve_model_spec(model_key)
    ckpt_dir = checkpoint_dir_for(models_dir, spec.key, training, seed, run_tag=run_tag)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    eff_max_len = max_len
    meta_path = ckpt_dir / "run_meta.json"
    if eff_max_len is None and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eff_max_len = int(meta.get("hyperparameters", {}).get("max_len", spec.max_len))
    if eff_max_len is None:
        eff_max_len = spec.max_len

    manifest = pd.read_csv(MANIFEST_CSV, encoding="utf-8", keep_default_na=False)
    ds_allow = set(datasets_filter or ["hifox"])
    sub = manifest[manifest["dataset"].isin(ds_allow)].copy()
    if testsets_filter:
        ts_allow = set(testsets_filter)
        sub = sub[sub["testset"].isin(ts_allow)].copy()

    # Keep only rows whose underlying data file exists
    sub = sub[[(ROOT / p).exists() for p in sub["path"]]].copy()
    if sub.empty:
        raise ValueError("No matching existing manifest testsets found for prediction.")

    # When max_eval_rows is set, align noisy subsets to the exact first N clean IDs of each (dataset, split)
    clean_id_filter: dict[tuple[str, str], list[str]] = {}
    if max_eval_rows is not None:
        for (ds, sp), _ in sub.groupby(["dataset", "split"]):
            clean_rows = manifest[(manifest["dataset"] == ds) & (manifest["split"] == sp) & (manifest["noise_type"] == "clean")]
            if not clean_rows.empty:
                clean_path = ROOT / str(clean_rows.iloc[0]["path"])
                cdf = pd.read_csv(clean_path, encoding="utf-8", dtype={"id": str}, keep_default_na=False)
                clean_id_filter[(str(ds), str(sp))] = cdf["id"].head(max_eval_rows).tolist()

    device = resolve_device(device_arg)
    model, tokenizer = load_checkpoint_for_inference(ckpt_dir, spec=spec)
    model.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[pathlib.Path] = []
    for row in tqdm(list(sub.itertuples()), desc=f"Predict {spec.key}/{training}/{seed}", leave=False):
        out_path = out_dir / f"{spec.key}__{training}__{normalizer}__{seed}__{row.testset}.csv"
        if out_path.exists() and not force:
            written.append(out_path)
            continue

        df = pd.read_csv(ROOT / row.path, encoding="utf-8", dtype={"id": str}, keep_default_na=False)
        key_ds_sp = (str(row.dataset), str(row.split))
        if key_ds_sp in clean_id_filter:
            allowed_ids = clean_id_filter[key_ds_sp]
            df = df.set_index("id").loc[[i for i in allowed_ids if i in set(df["id"])]].reset_index()

        text_col = "text" if row.noise_type == "clean" else "text_noisy"
        pred_df = _predict_single_df(model, tokenizer, df, text_col, eff_max_len, batch_size, device)
        pred_df.to_csv(out_path, index=False, encoding="utf-8")
        written.append(out_path)

    print(f"[PREDICTED] {len(written)} testset files in {out_dir}")
    return written


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    choices = canonical_model_keys() + ["hing_mbert", "hing_roberta"]
    parser = argparse.ArgumentParser(description="Generate prediction CSVs matching docs/eval_contract.md.")
    parser.add_argument("--model", required=True, choices=choices)
    parser.add_argument("--training", default="clean", choices=["clean", "augA", "augAll"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--normalizer", default="none", choices=["none", "rule"])
    parser.add_argument("--datasets", default="hifox", help="Comma-separated dataset names (default: hifox).")
    parser.add_argument("--testsets", default="", help="Comma-separated testset names (optional).")
    parser.add_argument("--max_eval_rows", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--models_dir", type=pathlib.Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--out_dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run_tag", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ts_list = [s.strip() for s in args.testsets.split(",") if s.strip()] if args.testsets else None
    ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()]
    run_prediction(
        model_key=args.model,
        training=args.training,
        seed=args.seed,
        normalizer=args.normalizer,
        datasets_filter=ds_list,
        testsets_filter=ts_list,
        max_eval_rows=args.max_eval_rows,
        batch_size=args.batch_size,
        max_len=args.max_len,
        device_arg=args.device,
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        run_tag=args.run_tag,
        force=args.force,
    )


if __name__ == "__main__":
    main()
