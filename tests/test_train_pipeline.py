"""Unit tests for P1 neural training, ByT5 pooling, prediction contract, and stage grid."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import pandas as pd
import torch
from transformers import T5Config, T5EncoderModel

from src.train.finetune import load_hifox_train, load_hifox_val
from src.train.models import (
    ByT5ForSequenceClassification,
    count_parameters,
    load_checkpoint,
    resolve_model_spec,
    save_checkpoint,
)
from src.train.predict import predict_texts, validate_pred_df
from src.train.run_stages import build_stage_grid, is_valid_checkpoint

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestTrainPipeline(unittest.TestCase):
    def test_model_registry_resolution(self):
        short, spec = resolve_model_spec("bert-base-multilingual-cased")
        self.assertEqual(short, "mbert")
        self.assertEqual(spec["arch"], "auto_seq_cls")

        short2, spec2 = resolve_model_spec("byt5")
        self.assertEqual(short2, "byt5")
        self.assertEqual(spec2["arch"], "byt5_encoder_mean_pool")

        with self.assertRaises(ValueError):
            resolve_model_spec("nonexistent-model")

    def test_byt5_encoder_mean_pool_head(self):
        cfg = T5Config(
            vocab_size=64,
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=1,
            num_heads=2,
            is_encoder_decoder=False,
        )
        encoder = T5EncoderModel(cfg)
        model = ByT5ForSequenceClassification(encoder=encoder, num_labels=2)
        input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
        attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        self.assertEqual(list(out["logits"].shape), [2, 2])
        tot, trn = count_parameters(model)
        self.assertGreater(tot, 0)
        self.assertEqual(tot, trn)

    def test_stage_grid_counts(self):
        self.assertEqual(len(build_stage_grid("1")), 6)
        self.assertEqual(len(build_stage_grid("2")), 12)
        self.assertEqual(len(build_stage_grid("3")), 36)
        self.assertEqual(len(build_stage_grid("all")), 54)

    def test_hifox_splits_and_no_test_leakage(self):
        tr_clean, y_clean = load_hifox_train("clean", seed=13)
        tr_aug_a, y_aug_a = load_hifox_train("augA", seed=13)
        tr_aug_all, y_aug_all = load_hifox_train("augAll", seed=13)
        val_texts, y_val = load_hifox_val(seed=13)

        self.assertEqual(len(tr_clean), 8564)
        self.assertEqual(len(y_clean), 8564)
        self.assertEqual(len(tr_aug_a), 17128)
        self.assertEqual(len(tr_aug_all), 17128)
        self.assertEqual(len(val_texts), 1836)
        self.assertEqual(set(y_val), {0, 1})

        # Ensure zero ID overlap between HiFoX train, val, and test
        tr_ids = set(pd.read_csv(ROOT / "data/processed/hifox_train.csv", dtype={"id": str})["id"])
        va_ids = set(pd.read_csv(ROOT / "data/processed/hifox_val.csv", dtype={"id": str})["id"])
        te_ids = set(pd.read_csv(ROOT / "data/processed/hifox_test.csv", dtype={"id": str})["id"])
        self.assertEqual(len(tr_ids & va_ids), 0)
        self.assertEqual(len(tr_ids & te_ids), 0)
        self.assertEqual(len(va_ids & te_ids), 0)

    def test_validate_pred_df_contract(self):
        df = pd.DataFrame(
            {
                "id": ["10", "20"],
                "prob_hate": [0.1, 0.9],
                "pred": [0, 1],
                "label": [0, 1],
            }
        )
        validate_pred_df(df, ["10", "20"], [0, 1])

        bad_prob = df.copy()
        bad_prob.loc[0, "prob_hate"] = 1.5
        with self.assertRaises(ValueError):
            validate_pred_df(bad_prob, ["10", "20"], [0, 1])

        bad_id = df.copy()
        bad_id.loc[0, "id"] = "99"
        with self.assertRaises(ValueError):
            validate_pred_df(bad_id, ["10", "20"], [0, 1])

    def test_is_valid_checkpoint_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            self.assertFalse(is_valid_checkpoint(p))

    def test_byt5_checkpoint_save_load_roundtrip(self):
        from transformers import ByT5Tokenizer

        cfg = T5Config(
            vocab_size=259,
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=1,
            num_heads=2,
            is_encoder_decoder=False,
        )
        encoder = T5EncoderModel(cfg)
        model = ByT5ForSequenceClassification(encoder=encoder, num_labels=2)
        tok = ByT5Tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "byt5_ckpt"
            save_checkpoint(
                model,
                tok,
                ckpt,
                {"short_name": "byt5", "hf_id": "google/byt5-small", "arch": "byt5_encoder_mean_pool", "num_labels": 2, "max_length": 64},
            )
            (ckpt / "train_meta.json").write_text('{"model":"byt5","training":"clean","seed":13}', encoding="utf-8")
            self.assertTrue(is_valid_checkpoint(ckpt))

            restored, r_tok, _ = load_checkpoint(ckpt, device=torch.device("cpu"))
            probs = predict_texts(restored, r_tok, ["kya baat hai", "accha din"], max_length=64, batch_size=2, device=torch.device("cpu"))
            self.assertEqual(len(probs), 2)
            self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())

    def test_run_stages_dry_run_relative_paths(self):
        from src.train.run_stages import run_stages

        res = run_stages(
            stage="1",
            models=["mbert"],
            ckpt_root=pathlib.Path("results/train_smoke/models"),
            preds_dir=pathlib.Path("results/train_smoke/preds"),
            state_file=pathlib.Path("results/train_smoke/stage_status.json"),
            failed_file=pathlib.Path("results/train_smoke/failed_experiments.json"),
            dry_run=True,
        )
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["n_runs"], 1)


if __name__ == "__main__":
    unittest.main()
