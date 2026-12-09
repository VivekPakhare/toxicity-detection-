"""Shared model registry, ByT5 classifier wrapper, and atomic checkpoint helpers."""

from __future__ import annotations

import json
import pathlib
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import yaml
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    T5EncoderModel,
)
from transformers.modeling_outputs import SequenceClassifierOutput

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS_YAML = ROOT / "configs" / "models.yaml"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_name: str
    arch: str
    max_len: int
    default_lr: float
    default_batch_size: int
    priority: int
    notes: str = ""


def load_model_registry(config_path: pathlib.Path = MODELS_YAML) -> tuple[dict[str, ModelSpec], dict[str, str]]:
    """Load canonical model specifications and key aliases from configs/models.yaml."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    specs: dict[str, ModelSpec] = {}
    for key, cfg in raw.get("models", {}).items():
        specs[str(key)] = ModelSpec(
            key=str(key),
            hf_name=str(cfg["hf_name"]),
            arch=str(cfg["arch"]),
            max_len=int(cfg["max_len"]),
            default_lr=float(cfg["default_lr"]),
            default_batch_size=int(cfg["default_batch_size"]),
            priority=int(cfg.get("priority", 99)),
            notes=str(cfg.get("notes", "")),
        )
    aliases = {str(k): str(v) for k, v in raw.get("aliases", {}).items()}
    return specs, aliases


def resolve_model_spec(model_key: str, config_path: pathlib.Path = MODELS_YAML) -> ModelSpec:
    """Resolve a model key (or alias) to its canonical ModelSpec."""
    specs, aliases = load_model_registry(config_path)
    canonical = aliases.get(model_key, model_key)
    if canonical not in specs:
        valid = ", ".join(sorted(specs))
        raise ValueError(f"Unknown model key {model_key!r}. Valid keys: {valid}")
    return specs[canonical]


def canonical_model_keys(config_path: pathlib.Path = MODELS_YAML) -> list[str]:
    """Return canonical fine-tuning model keys sorted by priority."""
    specs, _ = load_model_registry(config_path)
    return [k for k, _ in sorted(specs.items(), key=lambda item: item[1].priority)]


class ByT5ForSequenceClassification(nn.Module):
    """T5EncoderModel + attention-masked mean pooling + linear classification head."""

    def __init__(self, encoder: T5EncoderModel, num_labels: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config
        hidden_size = int(getattr(encoder.config, "d_model"))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.num_labels = num_labels

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SequenceClassifierOutput:
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = enc_out.last_hidden_state
        if attention_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            denom = mask.sum(dim=1).clamp(min=1e-9)
            pooled = (hidden * mask).sum(dim=1) / denom
        logits = self.classifier(self.dropout(pooled))
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)

    def save_pretrained(self, save_dir: str | pathlib.Path) -> None:
        out_dir = pathlib.Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out_dir)
        torch.save(
            {"classifier": self.classifier.state_dict(), "num_labels": self.num_labels},
            out_dir / "classifier_head.pt",
        )

    @classmethod
    def from_pretrained_dir(cls, load_dir: str | pathlib.Path) -> "ByT5ForSequenceClassification":
        src_dir = pathlib.Path(load_dir)
        encoder = _disable_remote_kernels(T5EncoderModel.from_pretrained(src_dir))
        head_state = torch.load(src_dir / "classifier_head.pt", map_location="cpu")
        wrapper = cls(encoder, num_labels=int(head_state.get("num_labels", 2)))
        wrapper.classifier.load_state_dict(head_state["classifier"])
        return wrapper


def _disable_remote_kernels(model: nn.Module) -> nn.Module:
    """Disable transformers 5.x Hub kernelization so offline/sandboxed CUDA training & eval work cleanly."""
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    if hasattr(model, "encoder") and hasattr(model.encoder, "set_use_kernels"):
        model.encoder.set_use_kernels(False)
    return model


def count_parameters(model: nn.Module) -> int:
    """Count total model parameters."""
    return sum(p.numel() for p in model.parameters())


def _load_pretrained_with_cache(loader_fn, hf_name: str, **kwargs):
    """Try local HF cache first to avoid offline retry timeouts; download from Hub if absent."""
    try:
        return loader_fn(hf_name, local_files_only=True, **kwargs)
    except OSError:
        return loader_fn(hf_name, **kwargs)


def load_tokenizer(hf_name: str):
    """Load fast/slow Hugging Face tokenizer."""
    return _load_pretrained_with_cache(AutoTokenizer.from_pretrained, hf_name)


def load_classifier_model(spec: ModelSpec, num_labels: int = 2) -> nn.Module:
    """Initialize sequence classifier according to ModelSpec.arch."""
    if spec.arch == "encoder":
        return _disable_remote_kernels(
            _load_pretrained_with_cache(
                AutoModelForSequenceClassification.from_pretrained, spec.hf_name, num_labels=num_labels
            )
        )
    if spec.arch == "t5_encoder_cls":
        encoder = _disable_remote_kernels(_load_pretrained_with_cache(T5EncoderModel.from_pretrained, spec.hf_name))
        return ByT5ForSequenceClassification(encoder, num_labels=num_labels)
    raise ValueError(f"Unsupported architecture {spec.arch!r} for model {spec.key!r}")


def load_checkpoint_for_inference(ckpt_dir: pathlib.Path, spec: ModelSpec | None = None):
    """Load saved classifier + tokenizer from checkpoint directory."""
    meta_path = ckpt_dir / "run_meta.json"
    if spec is None and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = resolve_model_spec(str(meta["model"]))

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    if (ckpt_dir / "classifier_head.pt").exists() or (spec is not None and spec.arch == "t5_encoder_cls"):
        model: nn.Module = ByT5ForSequenceClassification.from_pretrained_dir(ckpt_dir)
    else:
        model = _disable_remote_kernels(AutoModelForSequenceClassification.from_pretrained(ckpt_dir))
    return model, tokenizer


def is_finished_checkpoint(ckpt_dir: pathlib.Path) -> bool:
    """Return True if ckpt_dir contains run_meta.json, tokenizer, and weights."""
    if not (ckpt_dir / "run_meta.json").exists():
        return False
    has_weights = any(
        (ckpt_dir / name).exists()
        for name in ("model.safetensors", "pytorch_model.bin", "classifier_head.pt")
    )
    has_cfg = (ckpt_dir / "config.json").exists()
    return has_weights and has_cfg


def save_checkpoint_atomic(
    model: nn.Module,
    tokenizer: Any,
    target_dir: pathlib.Path,
    run_meta: dict[str, Any],
    history_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Write checkpoint, tokenizer, history, and metadata via staging dir before atomic replace."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".tmp_{target_dir.name}_", dir=str(target_dir.parent)))
    try:
        model.save_pretrained(tmp_dir)
        tokenizer.save_pretrained(tmp_dir)
        (tmp_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
        if history_rows:
            import pandas as pd

            pd.DataFrame(history_rows).to_csv(tmp_dir / "train_history.csv", index=False, encoding="utf-8")

        if target_dir.exists():
            shutil.rmtree(target_dir)
        tmp_dir.rename(target_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def load_hf_config(hf_name: str):
    """Load AutoConfig without downloading weights."""
    return _load_pretrained_with_cache(AutoConfig.from_pretrained, hf_name)
