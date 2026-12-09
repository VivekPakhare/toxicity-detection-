"""Verify loading, tokenization, classification head, and forward pass for all 6 models.

Run with:
    python -m src.train.verify_models
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
import traceback
import warnings

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, T5EncoderModel

from src.train.models import (
    MODEL_REGISTRY,
    ByT5ForSequenceClassification,
    build_model_and_tokenizer,
    count_parameters,
)
from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "results" / "train" / "model_verification.json"
OUT_CFG_JSON = ROOT / "results" / "train" / "model_verification_config.json"


def classify_error(exc: Exception) -> str:
    """Categorize loading failure into network, unavailable ID, cache, or architecture."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(k in msg for k in ["connection", "timeout", "dns", "name resolution", "offline", "httpsconnectionpool"]):
        return "network_failure"
    if any(k in msg for k in ["404", "repository not found", "is not a local folder", "does not appear to have"]):
        return "unavailable_model_id"
    if any(k in msg for k in ["cache", "safetensors", "corrupt", "checksum", "permission"]):
        return "cache_problem"
    return "architecture_or_runtime_error"


def verify_one(short_name: str, config_only: bool = False) -> dict[str, object]:
    """Load one model+tokenizer, run a benign Hinglish forward pass, and capture timings/warnings."""
    set_seed(13)
    spec = MODEL_REGISTRY[short_name]
    hf_id = spec["hf_id"]
    max_len = int(spec["max_length"])
    sample_texts = [
        "ye log bahut accha kaam kar rahe hai",
        "kya baat hai yaar",
    ]
    captured_warnings: list[str] = []
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            if config_only:
                cfg = AutoConfig.from_pretrained(hf_id, num_labels=2)
                tokenizer = AutoTokenizer.from_pretrained(hf_id)
                if spec["arch"] == "byt5_encoder_mean_pool":
                    encoder = T5EncoderModel(cfg)
                    model = ByT5ForSequenceClassification(encoder=encoder, num_labels=2)
                else:
                    model = AutoModelForSequenceClassification.from_config(cfg)
                meta = {"short_name": short_name, **spec, "num_labels": 2}
                status = "verified_config_and_tokenizer_only"
            else:
                model, tokenizer, meta = build_model_and_tokenizer(short_name, num_labels=2)
                status = "verified"
            t_load = time.perf_counter() - t0
            model.eval()

            enc = tokenizer(
                sample_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            t_fwd0 = time.perf_counter()
            with torch.no_grad():
                out = model(**enc)
                logits = out["logits"] if isinstance(out, dict) else out.logits
                probs = torch.softmax(logits, dim=-1)
            t_fwd = time.perf_counter() - t_fwd0

            total_p, train_p = count_parameters(model)
            for w in w_list:
                w_str = f"{w.category.__name__}: {w.message}"
                if w_str not in captured_warnings:
                    captured_warnings.append(w_str)

            res = {
                "short_name": short_name,
                "hf_id": hf_id,
                "arch": meta["arch"],
                "status": status,
                "error_category": None,
                "error": None,
                "tokenizer_class": type(tokenizer).__name__,
                "vocab_size": getattr(tokenizer, "vocab_size", None),
                "input_shape": list(enc["input_ids"].shape),
                "logits_shape": list(logits.shape),
                "probs_sample": [[round(float(x), 4) for x in row] for row in probs],
                "total_params": total_p,
                "trainable_params": train_p,
                "load_seconds": round(t_load, 2),
                "forward_seconds": round(t_fwd, 4),
                "warnings": captured_warnings[:10],
            }
            del model, tokenizer, enc, out, logits, probs
            gc.collect()
            return res
    except Exception as exc:
        return {
            "short_name": short_name,
            "hf_id": hf_id,
            "arch": MODEL_REGISTRY[short_name]["arch"],
            "status": "failed",
            "error_category": classify_error(exc),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "load_seconds": round(time.perf_counter() - t0, 2),
            "warnings": captured_warnings[:10],
        }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Verify loading and forward pass for all 6 models.")
    parser.add_argument("--config-only", action="store_true", help="Verify HF config, tokenizer, and architecture without downloading full weights.")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of model short names to verify.")
    args = parser.parse_args()

    chosen = args.models if args.models else list(MODEL_REGISTRY.keys())
    results: list[dict[str, object]] = []
    for short_name in chosen:
        print(f"Verifying {short_name} ({MODEL_REGISTRY[short_name]['hf_id']})...")
        res = verify_one(short_name, config_only=args.config_only)
        results.append(res)
        if res["status"].startswith("verified"):
            print(
                f"  {res['status']}: params={res['total_params']:,}, tok={res['tokenizer_class']}, "
                f"logits={res['logits_shape']}, load={res['load_seconds']}s, fwd={res['forward_seconds']}s"
            )
        else:
            print(f"  FAILED ({res['error_category']}): {res['error']}")

    out_path = OUT_CFG_JSON if args.config_only else OUT_JSON
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved verification report to {out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
