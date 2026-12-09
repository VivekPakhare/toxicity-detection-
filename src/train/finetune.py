"""Fine-tune any of the six neural models on HiFoX clean or augmented training splits.

Run example:
    python -m src.train.finetune --model mbert --training clean --seed 13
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
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

from src.train.models import (
    build_model_and_tokenizer,
    count_parameters,
    resolve_model_spec,
    save_checkpoint,
)
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
NOISY_DIR = ROOT / "data" / "noisy"
DEFAULT_CKPT_ROOT = ROOT / "models"


class TextLabelDataset(Dataset):
    """Simple text + binary label dataset preserving string IDs."""

    def __init__(self, texts: list[str], labels: list[int]) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], self.labels[idx]


def load_hifox_train(training: str, seed: int, max_rows: int | None = None) -> tuple[list[str], list[int]]:
    """Load HiFoX train split for clean, augA, or augAll without touching val/test."""
    clean_df = pd.read_csv(PROCESSED_DIR / "hifox_train.csv", encoding="utf-8", keep_default_na=False)
    if training == "clean":
        df = clean_df[["text", "hate"]].copy()
    elif training in {"augA", "augAll"}:
        aug_file = NOISY_DIR / f"hifox_train_{training}.csv"
        aug_df = pd.read_csv(aug_file, encoding="utf-8", keep_default_na=False)[["text_noisy", "hate"]].rename(
            columns={"text_noisy": "text"}
        )
        df = pd.concat([clean_df[["text", "hate"]], aug_df], ignore_index=True)
    else:
        raise ValueError(f"Unknown training regime: {training!r}. Expected clean, augA, or augAll.")

    if max_rows is not None and max_rows < len(df):
        # Stratified sample so smoke runs always include both classes
        half = max(1, max_rows // 2)
        c0 = df[df["hate"].astype(int) == 0].sample(n=min(half, int((df["hate"].astype(int) == 0).sum())), random_state=seed)
        c1 = df[df["hate"].astype(int) == 1].sample(n=min(max_rows - len(c0), int((df["hate"].astype(int) == 1).sum())), random_state=seed)
        df = pd.concat([c0, c1], ignore_index=True).sample(frac=1.0, random_state=seed)

    return df["text"].astype(str).tolist(), df["hate"].astype(int).tolist()


def load_hifox_val(seed: int, max_rows: int | None = None) -> tuple[list[str], list[int]]:
    """Load clean HiFoX validation split."""
    df = pd.read_csv(PROCESSED_DIR / "hifox_val.csv", encoding="utf-8", keep_default_na=False)
    if max_rows is not None and max_rows < len(df):
        half = max(1, max_rows // 2)
        c0 = df[df["hate"].astype(int) == 0].sample(n=min(half, int((df["hate"].astype(int) == 0).sum())), random_state=seed)
        c1 = df[df["hate"].astype(int) == 1].sample(n=min(max_rows - len(c0), int((df["hate"].astype(int) == 1).sum())), random_state=seed)
        df = pd.concat([c0, c1], ignore_index=True).sample(frac=1.0, random_state=seed)
    return df["text"].astype(str).tolist(), df["hate"].astype(int).tolist()


def _make_collate_fn(tokenizer: Any, max_length: int):
    def collate(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    return collate


def _extract_logits(outputs: Any) -> torch.Tensor:
    return outputs["logits"] if isinstance(outputs, dict) else outputs.logits


def evaluate_val(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Run deterministic validation pass and compute loss, macro_f1, f1_hate, accuracy."""
    model.eval()
    total_loss = 0.0
    n_total = 0
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = _extract_logits(model(**inputs))
            loss = loss_fn(logits, labels)
            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            n_total += bs
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    return {
        "val_loss": round(total_loss / max(1, n_total), 6),
        "val_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "val_f1_hate": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "val_accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
    }


def train_model(
    model_name: str,
    training: str,
    seed: int,
    out_dir: pathlib.Path | None = None,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float | None = None,
    weight_decay: float = 0.01,
    max_length: int | None = None,
    threshold: float = 0.5,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
) -> dict[str, Any]:
    """Train one model/regime/seed configuration and save the best checkpoint by val_macro_f1."""
    short, spec = resolve_model_spec(model_name)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eff_max_len = int(max_length if max_length is not None else spec["max_length"])
    eff_lr = float(lr if lr is not None else (3e-4 if short == "byt5" else 2e-5))
    ckpt_dir = out_dir if out_dir is not None else (DEFAULT_CKPT_ROOT / f"{short}__{training}__{seed}")

    t_start = time.perf_counter()
    train_texts, train_labels = load_hifox_train(training, seed=seed, max_rows=max_train_rows)
    val_texts, val_labels = load_hifox_val(seed=seed, max_rows=max_val_rows)

    classes = np.array([0, 1])
    weights_np = compute_class_weight("balanced", classes=classes, y=np.asarray(train_labels, dtype=int))
    class_weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    model, tokenizer, model_meta = build_model_and_tokenizer(short, num_labels=2)
    model.to(device)
    total_params, trainable_params = count_parameters(model)

    collate_fn = _make_collate_fn(tokenizer, eff_max_len)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        TextLabelDataset(train_texts, train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TextLabelDataset(val_texts, val_labels),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = max(1, int(0.1 * total_steps)) if total_steps >= 10 else 0

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_seen = 0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = _extract_logits(model(**inputs))
                    loss = loss_fn(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = _extract_logits(model(**inputs))
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        train_loss = round(running_loss / max(1, n_seen), 6)
        val_metrics = evaluate_val(model, val_loader, loss_fn, device)
        ep_sec = round(time.perf_counter() - t_ep, 2)
        ep_rec = {"epoch": epoch, "train_loss": train_loss, **val_metrics, "epoch_seconds": ep_sec}
        history.append(ep_rec)
        print(
            f"[{short} | {training} | seed={seed} | ep {epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} "
            f"val_macro_f1={val_metrics['val_macro_f1']:.4f} ({ep_sec}s)"
        )

        if val_metrics["val_macro_f1"] > best_f1:
            best_f1 = val_metrics["val_macro_f1"]
            best_epoch = epoch
            save_checkpoint(model, tokenizer, ckpt_dir, {**model_meta, "max_length": eff_max_len})

    total_elapsed = round(time.perf_counter() - t_start, 2)
    train_meta = {
        "model": short,
        "hf_id": spec["hf_id"],
        "arch": spec["arch"],
        "training": training,
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": eff_lr,
        "max_length": eff_max_len,
        "threshold": threshold,
        "train_rows": len(train_texts),
        "val_rows": len(val_texts),
        "class_weights": [round(float(w), 6) for w in weights_np],
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "total_elapsed_seconds": total_elapsed,
        "max_train_rows": max_train_rows,
        "max_val_rows": max_val_rows,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
    (ckpt_dir / "metrics.json").write_text(json.dumps({"history": history}, indent=2), encoding="utf-8")
    return train_meta


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Fine-tune a neural toxicity detector on HiFoX.")
    parser.add_argument("--model", required=True, help="Model short name or HF ID.")
    parser.add_argument("--training", required=True, choices=["clean", "augA", "augAll"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    args = parser.parse_args()

    meta = train_model(
        model_name=args.model,
        training=args.training,
        seed=args.seed,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        threshold=args.threshold,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
    )
    print(f"Saved best checkpoint (epoch={meta['best_epoch']}, val_macro_f1={meta['best_val_macro_f1']:.4f}).")


if __name__ == "__main__":
    main()
