"""Legacy model helpers retained for callers of the pre-Colab training API.

The active pipeline uses ``src.train.modeling`` and ``configs/models.yaml``.
Do not use this module to configure or start new training runs.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, T5EncoderModel

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "mbert": {"hf_id": "bert-base-multilingual-cased", "arch": "auto_seq_cls", "max_length": 128},
    "xlmr": {"hf_id": "xlm-roberta-base", "arch": "auto_seq_cls", "max_length": 128},
    "muril": {"hf_id": "google/muril-base-cased", "arch": "auto_seq_cls", "max_length": 128},
    "hingmbert": {"hf_id": "l3cube-pune/hing-mbert", "arch": "auto_seq_cls", "max_length": 128},
    "hingroberta": {"hf_id": "l3cube-pune/hing-roberta", "arch": "auto_seq_cls", "max_length": 128},
    "byt5": {"hf_id": "google/byt5-small", "arch": "byt5_encoder_mean_pool", "max_length": 256},
}

HF_TO_SHORT = {v["hf_id"]: k for k, v in MODEL_REGISTRY.items()}


def resolve_model_spec(model_name: str) -> tuple[str, dict[str, Any]]:
    """Accept either short contract name (e.g. 'mbert') or HF ID (e.g. 'bert-base-multilingual-cased')."""
    if model_name in MODEL_REGISTRY:
        return model_name, MODEL_REGISTRY[model_name]
    if model_name in HF_TO_SHORT:
        short = HF_TO_SHORT[model_name]
        return short, MODEL_REGISTRY[short]
    raise ValueError(f"Unknown model {model_name!r}. Valid: {list(MODEL_REGISTRY.keys())} or {list(HF_TO_SHORT.keys())}")


class ByT5ForSequenceClassification(nn.Module):
    """ByT5 encoder + masked mean pooling + linear classification head."""

    def __init__(self, encoder: T5EncoderModel, num_labels: int = 2, dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        hidden_size = int(encoder.config.d_model)
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        if attention_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        logits = self.classifier(self.dropout(pooled))
        return {"logits": logits}


def build_model_and_tokenizer(model_name: str, num_labels: int = 2) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load tokenizer and classification model for any of the six supported architectures."""
    short, spec = resolve_model_spec(model_name)
    hf_id = spec["hf_id"]
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    if spec["arch"] == "byt5_encoder_mean_pool":
        encoder = T5EncoderModel.from_pretrained(hf_id)
        model: nn.Module = ByT5ForSequenceClassification(encoder=encoder, num_labels=num_labels)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=num_labels)

    return model, tokenizer, {"short_name": short, **spec, "num_labels": num_labels}


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def save_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    ckpt_dir: pathlib.Path,
    meta: dict[str, Any],
) -> None:
    """Save model weights, tokenizer, and metadata to `ckpt_dir`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(ckpt_dir)
    if isinstance(model, ByT5ForSequenceClassification):
        model.encoder.save_pretrained(ckpt_dir)
        torch.save(model.classifier.state_dict(), ckpt_dir / "classifier_head.pt")
    else:
        model.save_pretrained(ckpt_dir)
    (ckpt_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_checkpoint(ckpt_dir: pathlib.Path, device: torch.device) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Restore model, tokenizer, and metadata from a saved checkpoint directory."""
    meta = json.loads((ckpt_dir / "model_meta.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    if meta.get("arch") == "byt5_encoder_mean_pool":
        encoder = T5EncoderModel.from_pretrained(ckpt_dir)
        model: nn.Module = ByT5ForSequenceClassification(
            encoder=encoder,
            num_labels=int(meta.get("num_labels", 2)),
        )
        head_state = torch.load(ckpt_dir / "classifier_head.pt", map_location=device)
        model.classifier.load_state_dict(head_state)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
    model.to(device)
    model.eval()
    return model, tokenizer, meta
