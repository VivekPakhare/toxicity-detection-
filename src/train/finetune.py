"""Reusable GPU/CPU fine-tuning pipeline for Hinglish toxicity sequence classifiers.

Run with:
    python -m src.train.finetune --model muril --training clean --seed 13
    python -m src.train.finetune --model muril --training clean --seed 13 --smoke
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

from src.train.modeling import (
    canonical_model_keys,
    is_finished_checkpoint,
    load_classifier_model,
    load_tokenizer,
    resolve_model_spec,
    save_checkpoint_atomic,
)
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
NOISY_DIR = ROOT / "data" / "noisy"
DEFAULT_MODELS_DIR = ROOT / "models"
VALID_REGIMES = ("clean", "augA", "augAll")


class TokenizedTextDataset(Dataset):
    """Minimal map-style dataset holding pre-tokenized sequences and binary labels."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int] | None = None) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.token_type_ids = encodings.get("token_type_ids")
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def validate_hifox_dataframe(df: pd.DataFrame, text_col: str, name: str) -> None:
    """Validate required columns, non-empty text/IDs, and strict binary {0,1} hate labels."""
    missing = [c for c in ("id", text_col, "hate") if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
    if df["id"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name} contains empty IDs.")
    if df[text_col].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name} contains empty texts in {text_col!r}.")
    labels = set(df["hate"].astype(str).str.strip())
    if not labels.issubset({"0", "1"}):
        raise ValueError(f"{name} has non-binary hate labels: {sorted(labels)}")


def load_hifox_training_and_val(
    training: str,
    seed: int,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
    processed_dir: pathlib.Path = PROCESSED_DIR,
    noisy_dir: pathlib.Path = NOISY_DIR,
) -> tuple[list[str], list[int], list[str], list[int]]:
    """Load permitted HiFoX Task A train/val splits without regenerating splits."""
    if training not in VALID_REGIMES:
        raise ValueError(f"Unsupported training regime {training!r}; expected one of {VALID_REGIMES}")

    train_clean = pd.read_csv(
        processed_dir / "hifox_train.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False
    )
    val_clean = pd.read_csv(
        processed_dir / "hifox_val.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False
    )
    validate_hifox_dataframe(train_clean, "text", "hifox_train.csv")
    validate_hifox_dataframe(val_clean, "text", "hifox_val.csv")

    if training == "clean":
        train_texts = train_clean["text"].astype(str).tolist()
        train_labels = train_clean["hate"].astype(int).tolist()
    else:
        aug_file = "hifox_train_augA.csv" if training == "augA" else "hifox_train_augAll.csv"
        aug_df = pd.read_csv(noisy_dir / aug_file, encoding="utf-8", dtype={"id": str}, keep_default_na=False)
        validate_hifox_dataframe(aug_df, "text_noisy", aug_file)
        train_texts = train_clean["text"].astype(str).tolist() + aug_df["text_noisy"].astype(str).tolist()
        train_labels = train_clean["hate"].astype(int).tolist() + aug_df["hate"].astype(int).tolist()

    if max_train_rows is not None and max_train_rows < len(train_texts):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(train_texts), size=max_train_rows, replace=False)
        chosen_sorted = sorted(int(i) for i in chosen)
        train_texts = [train_texts[i] for i in chosen_sorted]
        train_labels = [train_labels[i] for i in chosen_sorted]

    val_texts = val_clean["text"].astype(str).tolist()
    val_labels = val_clean["hate"].astype(int).tolist()
    if max_eval_rows is not None and max_eval_rows < len(val_texts):
        val_texts = val_texts[:max_eval_rows]
        val_labels = val_labels[:max_eval_rows]

    return train_texts, train_labels, val_texts, val_labels


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve torch device cleanly."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _select_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def compute_classification_metrics(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> dict[str, Any]:
    """Compute accuracy, precision, recall, macro-F1, per-class F1, and confusion matrix."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    per_class = f1_score(yt, yp, labels=[0, 1], average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision_hate": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        "recall_hate": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "f1_non_hate": float(per_class[0]),
        "f1_hate": float(per_class[1]),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[float, dict[str, Any]]:
    """Run validation loop and return (avg_val_loss, classification_metrics)."""
    model.eval()
    total_loss = 0.0
    n_items = 0
    preds: list[int] = []
    labels_all: list[int] = []
    use_amp = amp_dtype is not None

    with torch.inference_mode():
        for batch in loader:
            y = batch["labels"]
            bs = int(y.shape[0])
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(**inputs)
                loss = torch.nn.functional.cross_entropy(out.logits.float(), y.to(device))
            total_loss += float(loss.item()) * bs
            n_items += bs
            batch_preds = out.logits.argmax(dim=-1).cpu().tolist()
            preds.extend(int(p) for p in batch_preds)
            labels_all.extend(int(v) for v in y.tolist())

    avg_loss = total_loss / max(n_items, 1)
    return avg_loss, compute_classification_metrics(labels_all, preds)


def checkpoint_dir_for(
    models_dir: pathlib.Path,
    model_key: str,
    training: str,
    seed: int,
    run_tag: str = "",
) -> pathlib.Path:
    """Build deterministic checkpoint directory name."""
    suffix = f"__{run_tag}" if run_tag else ""
    return models_dir / f"{model_key}__{training}__{seed}{suffix}"


def run_training(
    model_key: str,
    training: str = "clean",
    seed: int = 13,
    epochs: int = 3,
    lr: float | None = None,
    batch_size: int | None = None,
    max_len: int | None = None,
    patience: int = 2,
    grad_accum: int = 1,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    grad_clip: float = 1.0,
    device_arg: str = "auto",
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
    models_dir: pathlib.Path = DEFAULT_MODELS_DIR,
    run_tag: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Train one sequence classifier on HiFoX and atomically save the best checkpoint."""
    spec = resolve_model_spec(model_key)
    target_dir = checkpoint_dir_for(models_dir, spec.key, training, seed, run_tag=run_tag)
    if is_finished_checkpoint(target_dir) and not force:
        print(f"[SKIP] Existing finished checkpoint found at {target_dir}")
        return json.loads((target_dir / "run_meta.json").read_text(encoding="utf-8"))

    set_seed(seed)
    device = resolve_device(device_arg)
    amp_dtype = _select_amp_dtype(device)

    eff_lr = float(lr if lr is not None else spec.default_lr)
    eff_bs = int(batch_size if batch_size is not None else spec.default_batch_size)
    eff_max_len = int(max_len if max_len is not None else spec.max_len)

    t0 = time.perf_counter()
    train_texts, train_labels, val_texts, val_labels = load_hifox_training_and_val(
        training=training,
        seed=seed,
        max_train_rows=max_train_rows,
        max_eval_rows=max_eval_rows,
    )

    tokenizer = load_tokenizer(spec.hf_name)
    model = load_classifier_model(spec, num_labels=2)
    model.to(device)

    train_enc = tokenizer(train_texts, truncation=True, max_length=eff_max_len)
    val_enc = tokenizer(val_texts, truncation=True, max_length=eff_max_len)
    train_ds = TokenizedTextDataset(train_enc, train_labels)
    val_ds = TokenizedTextDataset(val_enc, val_labels)

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if device.type == "cuda" else None,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=eff_bs,
        shuffle=True,
        generator=gen,
        collate_fn=collator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(eff_bs * 2, 16),
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    use_amp = amp_dtype is not None

    best_f1 = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f"{spec.key} | {training} | seed={seed} | ep {epoch}/{epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            y = batch["labels"].to(device)
            bs = int(y.shape[0])
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(**inputs)
                raw_loss = torch.nn.functional.cross_entropy(out.logits.float(), y)
                loss = raw_loss / max(1, grad_accum)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(raw_loss.item()) * bs
            seen += bs

            if step % grad_accum == 0 or step == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=f"{running_loss / max(seen, 1):.4f}")

        train_loss = running_loss / max(seen, 1)
        val_loss, val_metrics = evaluate_loader(model, val_loader, device, amp_dtype)
        val_f1 = float(val_metrics["macro_f1"])

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_accuracy": round(val_metrics["accuracy"], 6),
                "val_precision_hate": round(val_metrics["precision_hate"], 6),
                "val_recall_hate": round(val_metrics["recall_hate"], 6),
                "val_macro_f1": round(val_f1, 6),
                "val_f1_non_hate": round(val_metrics["f1_non_hate"], 6),
                "val_f1_hate": round(val_metrics["f1_hate"], 6),
                "val_cm": json.dumps(val_metrics["confusion_matrix"]),
            }
        )
        print(
            f"[{spec.key} | {training} | seed={seed} | epoch={epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_macro_f1={val_f1:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience and epoch < epochs:
                print(f"[EARLY STOP] No val macro-F1 improvement for {patience} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(copy.deepcopy(best_state))

    elapsed = round(time.perf_counter() - t0, 2)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" and torch.cuda.is_available() else "cpu"
    run_meta: dict[str, Any] = {
        "model": spec.key,
        "hf_name": spec.hf_name,
        "arch": spec.arch,
        "training": training,
        "seed": int(seed),
        "run_tag": run_tag,
        "checkpoint_dir": str(target_dir),
        "hyperparameters": {
            "epochs": epochs,
            "lr": eff_lr,
            "batch_size": eff_bs,
            "grad_accum": grad_accum,
            "max_len": eff_max_len,
            "patience": patience,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "grad_clip": grad_clip,
            "loss": "CrossEntropyLoss (unweighted)",
            "mixed_precision": str(amp_dtype) if amp_dtype is not None else "none",
            "max_train_rows": max_train_rows,
            "max_eval_rows": max_eval_rows,
        },
        "val_macro_f1_per_epoch": [r["val_macro_f1"] for r in history_rows],
        "train_loss_per_epoch": [r["train_loss"] for r in history_rows],
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_metrics": best_metrics,
        "device": str(device),
        "gpu_name": gpu_name,
        "seconds": elapsed,
        "rows_trained": len(train_texts),
        "rows_val": len(val_texts),
        "package_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "accelerate": __import__("accelerate").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    save_checkpoint_atomic(model, tokenizer, target_dir, run_meta, history_rows=history_rows)
    print(f"[SAVED] Best checkpoint -> {target_dir} (best_epoch={best_epoch}, val_macro_f1={best_f1:.4f}, time={elapsed}s)")
    return run_meta


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    choices = canonical_model_keys() + ["hing_mbert", "hing_roberta"]
    parser = argparse.ArgumentParser(description="Fine-tune a toxicity classifier on HiFoX Task A.")
    parser.add_argument("--model", required=True, choices=choices, help="Canonical model key.")
    parser.add_argument("--training", default="clean", choices=VALID_REGIMES, help="Training regime.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed (e.g. 13, 42, 2026).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (defaults from configs/models.yaml).")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--patience", type=int, default=2, help="Early stopping patience (0 disables).")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--max_train_rows", type=int, default=None)
    parser.add_argument("--max_eval_rows", type=int, default=None)
    parser.add_argument("--models_dir", type=pathlib.Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--run_tag", default="", help="Optional suffix (e.g. 'smoke') to isolate checkpoints.")
    parser.add_argument("--smoke", action="store_true", help="Preset: 1 epoch, max_train_rows=400, max_eval_rows=200, run_tag='smoke', models_dir='models_smoke'.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing finished checkpoint.")
    args = parser.parse_args()

    epochs = args.epochs
    max_train = args.max_train_rows
    max_eval = args.max_eval_rows
    run_tag = args.run_tag
    models_dir = args.models_dir
    if args.smoke:
        if epochs == 3:
            epochs = 1
        if max_train is None:
            max_train = 400
        if max_eval is None:
            max_eval = 200
        if not run_tag:
            run_tag = "smoke"
        if models_dir == DEFAULT_MODELS_DIR:
            models_dir = ROOT / "models_smoke"

    run_training(
        model_key=args.model,
        training=args.training,
        seed=args.seed,
        epochs=epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        patience=args.patience,
        device_arg=args.device,
        max_train_rows=max_train,
        max_eval_rows=max_eval,
        models_dir=models_dir,
        run_tag=run_tag,
        force=args.force,
    )


if __name__ == "__main__":
    main()
