"""Unit tests for the reusable neural training, prediction, and HiFoX evaluation pipeline."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import pandas as pd
import torch
from transformers import T5Config, T5EncoderModel

ROOT = pathlib.Path(__file__).resolve().parents[1]

from scripts.eval_hifox import evaluate_hifox_preds
import src.eval.run as eval_run
import scripts.eval_hifox as eval_hifox
from src.train.finetune import (
    checkpoint_dir_for,
    compute_classification_metrics,
    validate_hifox_dataframe,
)
from src.train.modeling import (
    ByT5ForSequenceClassification,
    canonical_model_keys,
    is_finished_checkpoint,
    resolve_model_spec,
)


class TestTrainPipeline(unittest.TestCase):
    def test_all_six_canonical_model_keys_and_aliases_resolve(self):
        keys = canonical_model_keys()
        self.assertEqual(set(keys), {"mbert", "xlmr", "muril", "hingmbert", "hingroberta", "byt5"})
        self.assertEqual(resolve_model_spec("hing_mbert").key, "hingmbert")
        self.assertEqual(resolve_model_spec("hing_roberta").key, "hingroberta")
        self.assertEqual(resolve_model_spec("muril").hf_name, "google/muril-base-cased")
        self.assertEqual(resolve_model_spec("byt5").arch, "t5_encoder_cls")
        self.assertEqual(resolve_model_spec("byt5").max_len, 384)

    def test_byt5_wrapper_forward_save_and_reload(self):
        cfg = T5Config(
            vocab_size=384,
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=1,
            num_heads=2,
        )
        encoder = T5EncoderModel(cfg)
        wrapper = ByT5ForSequenceClassification(encoder, num_labels=2)
        input_ids = torch.tensor([[1, 5, 9, 0], [2, 6, 0, 0]], dtype=torch.long)
        attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)
        labels = torch.tensor([0, 1], dtype=torch.long)
        out = wrapper(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        self.assertEqual(tuple(out.logits.shape), (2, 2))
        self.assertIsNotNone(out.loss)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "byt5_ckpt"
            wrapper.save_pretrained(ckpt)
            reloaded = ByT5ForSequenceClassification.from_pretrained_dir(ckpt)
            wrapper.eval()
            reloaded.eval()
            with torch.inference_mode():
                orig_logits = wrapper(input_ids=input_ids, attention_mask=attention_mask).logits
                new_logits = reloaded(input_ids=input_ids, attention_mask=attention_mask).logits
            self.assertTrue(torch.allclose(orig_logits, new_logits, atol=1e-5))

    def test_validate_hifox_dataframe_catches_invalid_labels_and_empty_text(self):
        good = pd.DataFrame({"id": ["1", "2"], "text": ["hello", "world"], "hate": ["0", "1"]})
        validate_hifox_dataframe(good, "text", "good")

        bad_label = good.copy()
        bad_label.loc[0, "hate"] = "2"
        with self.assertRaises(ValueError):
            validate_hifox_dataframe(bad_label, "text", "bad_label")

        bad_empty = good.copy()
        bad_empty.loc[1, "text"] = "   "
        with self.assertRaises(ValueError):
            validate_hifox_dataframe(bad_empty, "text", "bad_empty")

    def test_checkpoint_dir_and_finished_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = pathlib.Path(tmp)
            cdir = checkpoint_dir_for(mdir, "muril", "clean", 13, run_tag="smoke")
            self.assertEqual(cdir.name, "muril__clean__13__smoke")
            self.assertFalse(is_finished_checkpoint(cdir))
            cdir.mkdir(parents=True)
            (cdir / "run_meta.json").write_text("{}", encoding="utf-8")
            (cdir / "config.json").write_text("{}", encoding="utf-8")
            # Still incomplete without weights
            self.assertFalse(is_finished_checkpoint(cdir))
            (cdir / "model.safetensors").write_bytes(b"stub")
            self.assertTrue(is_finished_checkpoint(cdir))

    def test_classification_metrics_and_smoke_eval_delegation(self):
        m = compute_classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["precision_hate"], 2.0 / 3.0)
        self.assertAlmostEqual(m["recall_hate"], 1.0)
        self.assertEqual(m["confusion_matrix"], [[1, 1], [0, 2]])

        # Build a tiny contract fixture from the official HiFoX test split; the test
        # must not rely on generated smoke predictions being checked into the repo.
        orig_manifest = eval_run.MANIFEST_CSV
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            manifest = pd.read_csv(ROOT / "data/eval/testset_manifest.csv", encoding="utf-8")
            manifest = manifest[manifest["testset"] == "hifox-test-clean"].copy()
            eval_hifox.MANIFEST_CSV = tmp_path / "manifest.csv"
            manifest.to_csv(eval_hifox.MANIFEST_CSV, index=False, encoding="utf-8")
            source = pd.read_csv(ROOT / "data/processed/hifox_test.csv", dtype={"id": str}).head(32)
            pred_dir = tmp_path / "preds"
            pred_dir.mkdir()
            pd.DataFrame({
                "id": source["id"].astype(str),
                "prob_hate": [0.5] * len(source),
                "pred": [0] * len(source),
                "label": source["hate"].astype(int),
            }).to_csv(pred_dir / "mbert__clean__none__13__hifox-test-clean.csv", index=False)
            out_dir = pathlib.Path(tmp) / "eval_out"
            long_df, agg_df, skipped = evaluate_hifox.evaluate_hifox_preds(pred_dir, out_dir)
            self.assertEqual(eval_run.MANIFEST_CSV, orig_manifest)
            self.assertEqual(skipped, [])
            self.assertGreater(len(long_df), 0)
            self.assertGreater(len(agg_df), 0)
            self.assertTrue((out_dir / "metrics_long.csv").exists())
            self.assertTrue((out_dir / "metrics_agg.csv").exists())
            self.assertTrue((out_dir / "classification_details.csv").exists())
            self.assertTrue((out_dir / "classification_seed_summary.csv").exists())
            eval_hifox.MANIFEST_CSV = ROOT / "data" / "eval" / "testset_manifest.csv"

    def test_colab_notebook_valid_json_and_13_sections(self):
        nb_path = ROOT / "notebooks" / "colab_gpu_training.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        md_text = "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"
        )
        for sec in [
            "1. Environment Setup",
            "2. GPU Verification",
            "3. Google Drive Mounting",
            "4. Repository Setup",
            "5. Dataset Loading",
            "6. Data Validation",
            "7. Model Selection",
            "8. Tokenization",
            "9. Training",
            "10. Validation Summary",
            "11. Testing",
            "12. Prediction Saving",
            "13. Metrics & Experiment Summary",
        ]:
            self.assertIn(sec, md_text)


if __name__ == "__main__":
    unittest.main()
