"""Integration and schema tests for Hate_speech_dataset.csv, THAR-Dataset.csv, and Hinglish_Profanity_List.csv."""

from __future__ import annotations

import pathlib
import unittest

import pandas as pd

from src.data.build import load_srivastava, load_thar
from src.data.text_utils import normalize_for_dedup

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


class TestNewDatasetsIntegration(unittest.TestCase):
    def test_lexicon_root_is_exact_duplicate(self):
        root_lex = ROOT / "Hinglish_Profanity_List.csv"
        existing_lex = ROOT / "datasets" / "Hinglish-Offensive-Text-Classification-main" / "Hinglish_Profanity_List.csv"
        self.assertEqual(root_lex.read_bytes(), existing_lex.read_bytes())

    def test_srivastava_processed_schema_labels_and_no_leakage(self):
        dfs = [
            pd.read_csv(
                PROCESSED / f"srivastava_{sp}.csv",
                encoding="utf-8",
                dtype={"id": str, "label_original": str},
                keep_default_na=False,
            )
            for sp in ["train", "val", "test"]
        ]
        full = pd.concat(dfs, ignore_index=True)
        self.assertEqual(len(full), 9669)
        self.assertEqual(
            list(full.columns),
            ["dataset", "split", "id", "text", "hate", "label_original", "lang_source"],
        )
        self.assertEqual(full["id"].nunique(), 9669)
        self.assertTrue((full["text"].str.strip() != "").all())
        self.assertFalse((full["text"].str.strip() == "#NAME?").any())

        # Label mapping integrity
        for r in full[["hate", "label_original", "lang_source"]].drop_duplicates().itertuples():
            if r.label_original in {"0", "2", "4"}:
                self.assertEqual(int(r.hate), 0)
            elif r.label_original in {"1", "3", "5"}:
                self.assertEqual(int(r.hate), 1)
            else:
                self.fail(f"Unexpected label_original={r.label_original!r}")

        # No normalized-text leakage across splits
        full["_norm"] = full["text"].map(normalize_for_dedup)
        non_empty = full[full["_norm"] != ""]
        self.assertTrue((non_empty.groupby("_norm")["split"].nunique() == 1).all())

        # Determinism check (compare split assignment keyed by id)
        reloaded = load_srivastava(ROOT / "Hate_speech_dataset.csv", seed=13)
        self.assertEqual(dict(zip(full["id"], full["split"])), dict(zip(reloaded["id"], reloaded["split"])))

    def test_thar_processed_schema_labels_and_no_leakage(self):
        dfs = [
            pd.read_csv(PROCESSED / f"thar_{sp}.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False)
            for sp in ["train", "val", "test"]
        ]
        full = pd.concat(dfs, ignore_index=True)
        self.assertEqual(len(full), 11549)
        self.assertEqual(
            list(full.columns),
            ["dataset", "split", "id", "text", "subtask1", "subtask2", "label_original"],
        )
        self.assertNotIn("hate", full.columns)
        self.assertEqual(full["id"].nunique(), 11549)
        self.assertEqual(set(full["subtask1"]), {"AntiReligion", "Non-AntiReligion"})
        self.assertEqual(set(full["subtask2"]), {"None", "Islam", "Hinduism", "Christianity"})
        self.assertEqual(full["subtask1"].value_counts().to_dict(), {"Non-AntiReligion": 6095, "AntiReligion": 5454})

        # No normalized-text leakage across splits
        full["_norm"] = full["text"].map(normalize_for_dedup)
        non_empty = full[full["_norm"] != ""]
        self.assertTrue((non_empty.groupby("_norm")["split"].nunique() == 1).all())

        # Determinism check (compare split assignment keyed by id)
        reloaded = load_thar(ROOT / "THAR-Dataset.csv", seed=13)
        self.assertEqual(dict(zip(full["id"], full["split"])), dict(zip(reloaded["id"], reloaded["split"])))

    def test_existing_datasets_and_manifest_unchanged(self):
        expected_rows = {
            "hifox": (8564, 1836, 1835),
            "prism": (17704, 2950, 8852),
            "hasoc2021": (2564, 255, 2092),
            "indohatespeech": (55239, 10969, 10358),
        }
        for ds, (n_tr, n_va, n_te) in expected_rows.items():
            for sp, n_exp in [("train", n_tr), ("val", n_va), ("test", n_te)]:
                df = pd.read_csv(PROCESSED / f"{ds}_{sp}.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False)
                self.assertEqual(len(df), n_exp, f"{ds}_{sp} row count changed")
        manifest = pd.read_csv(ROOT / "data" / "eval" / "testset_manifest.csv", encoding="utf-8")
        self.assertEqual(len(manifest), 130)

    def test_no_test_split_in_noise_prevalence(self):
        prev_split = pd.read_csv(ROOT / "results" / "noise" / "new_datasets_prevalence_by_split.csv", encoding="utf-8")
        self.assertEqual(set(prev_split["split"].unique()), {"train", "val"})


if __name__ == "__main__":
    unittest.main()
