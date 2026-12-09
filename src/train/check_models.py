"""Verify Hugging Face tokenizer, config, and optional weight compatibility across models.

Run with:
    python -m src.train.check_models
    python -m src.train.check_models --models muril mbert --load-weights
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

from src.train.modeling import (
    canonical_model_keys,
    count_parameters,
    load_classifier_model,
    load_hf_config,
    load_tokenizer,
    resolve_model_spec,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_CSV = ROOT / "results" / "models_check.csv"

CLEAN_PROBE = "yeh insaan bakwaas hai"
NOISY_PROBE = "yeh ins@n b@kw@as h@i"


def check_models(
    model_keys: list[str] | None = None,
    load_weights: bool = False,
    out_csv: pathlib.Path = OUT_CSV,
) -> pd.DataFrame:
    """Check tokenizer, config, token counts, and optionally full weights for selected model keys."""
    keys = model_keys or canonical_model_keys()
    rows: list[dict[str, object]] = []

    for raw_key in keys:
        spec = resolve_model_spec(raw_key)
        row: dict[str, object] = {
            "model": spec.key,
            "hf_name": spec.hf_name,
            "arch": spec.arch,
            "max_len": spec.max_len,
            "tokenizer_ok": False,
            "config_ok": False,
            "weights_checked": bool(load_weights),
            "weights_ok": None if not load_weights else False,
            "vocab_size": "",
            "param_count": "",
            "clean_tokens": "",
            "noisy_tokens": "",
            "error": "",
        }
        try:
            tok = load_tokenizer(spec.hf_name)
            row["tokenizer_ok"] = True
            row["vocab_size"] = int(len(tok))
            row["clean_tokens"] = int(len(tok.encode(CLEAN_PROBE, add_special_tokens=True)))
            row["noisy_tokens"] = int(len(tok.encode(NOISY_PROBE, add_special_tokens=True)))
        except Exception as exc:
            row["error"] = f"tokenizer: {type(exc).__name__}: {exc}"

        try:
            cfg = load_hf_config(spec.hf_name)
            row["config_ok"] = True
            if not row["vocab_size"] and getattr(cfg, "vocab_size", None):
                row["vocab_size"] = int(cfg.vocab_size)
        except Exception as exc:
            prefix = f"{row['error']} | " if row["error"] else ""
            row["error"] = f"{prefix}config: {type(exc).__name__}: {exc}"

        if load_weights and row["config_ok"]:
            try:
                model = load_classifier_model(spec, num_labels=2)
                row["weights_ok"] = True
                row["param_count"] = int(count_parameters(model))
                del model
            except Exception as exc:
                prefix = f"{row['error']} | " if row["error"] else ""
                row["error"] = f"{prefix}weights: {type(exc).__name__}: {exc}"

        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    return df


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Verify model configs, tokenizers, and optional weights.")
    parser.add_argument("--models", nargs="*", default=None, help="Model keys from configs/models.yaml.")
    parser.add_argument("--load-weights", action="store_true", help="Also download/load full model weights.")
    parser.add_argument("--out", type=pathlib.Path, default=OUT_CSV, help="Output CSV path.")
    args = parser.parse_args()

    df = check_models(args.models, load_weights=args.load_weights, out_csv=args.out)
    print(df.to_string(index=False))
    print(f"\nSaved model check report to {args.out}")


if __name__ == "__main__":
    main()
