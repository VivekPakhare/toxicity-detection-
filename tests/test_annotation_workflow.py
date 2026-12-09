"""End-to-end tests for the human annotation workflow using temporary file copies."""

from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile
import unittest

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "annotation" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prepare_sheets import TASK_SPECS, prepare_all
from summarize import summarize_all
from validate import validate_all


def _copy_sources_into_tmp(tmp_root: pathlib.Path) -> None:
    """Copy source CSVs into an isolated temp workspace so real annotation files are untouched."""
    for spec in TASK_SPECS:
        src = ROOT / str(spec["source"])
        dst = tmp_root / str(spec["source"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


class TestAnnotationWorkflow(unittest.TestCase):
    def test_real_annotation_sheets_pass_schema_validation(self):
        errors = validate_all(ROOT, strict_complete=False)
        self.assertEqual(errors, [])

    def test_real_sources_unchanged_and_counts_exact(self):
        expected = {
            "A1_natural_hasoc2021": 120,
            "A2_natural_hifox": 120,
            "A3_natural_indohatespeech": 120,
            "B_generator_validation": 180,
            "C_detector_validation": 248,
            "D_prism_label_audit": 150,
            "E1_variants_hasoc2021": 232,
            "E2_variants_hifox": 478,
            "E3_variants_indohatespeech": 527,
            "E4_variants_prism": 540,
        }
        summary_df, dbl_df = summarize_all(ROOT, update_tracker=False)
        counts = dict(zip(summary_df["task_id"], summary_df["row_count"]))
        self.assertEqual(counts, expected)
        self.assertEqual(int(summary_df["row_count"].sum()), 2715)
        self.assertEqual(dbl_df["double_rows"].tolist(), [20, 20, 20])

    def test_temp_copy_catches_corruption_and_validates_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = pathlib.Path(tmp)
            _copy_sources_into_tmp(tmp_root)
            prepare_all(tmp_root, force=True)

            # Baseline blank sheets pass schema check, fail strict_complete
            self.assertEqual(validate_all(tmp_root, strict_complete=False), [])
            self.assertGreater(len(validate_all(tmp_root, strict_complete=True)), 0)

            # 1. Duplicate ID detection in Task D
            prism_path = tmp_root / "annotation" / "tasks" / "prism_label_audit_sample.csv"
            prism_df = pd.read_csv(prism_path, encoding="utf-8", dtype=str, keep_default_na=False)
            bad_dup = pd.concat([prism_df.iloc[[0]], prism_df.iloc[1:]], ignore_index=True)
            bad_dup.loc[1, "id"] = bad_dup.loc[0, "id"]
            bad_dup.to_csv(prism_path, index=False, encoding="utf-8")
            errs = validate_all(tmp_root, strict_complete=False)
            self.assertTrue(any("duplicate keys" in e for e in errs))
            prism_df.to_csv(prism_path, index=False, encoding="utf-8")

            # 2. Invalid annotation value detection in Task B & Task D
            prism_df.loc[0, "human_label"] = "maybe"
            prism_df.loc[0, "confidence"] = "high"
            prism_df.loc[0, "annotator"] = "piyush"
            prism_df.to_csv(prism_path, index=False, encoding="utf-8")
            errs = validate_all(tmp_root, strict_complete=False)
            self.assertTrue(any("Invalid values in 'human_label'" in e for e in errs))
            prism_df.loc[0, ["human_label", "confidence", "annotator"]] = ""
            prism_df.to_csv(prism_path, index=False, encoding="utf-8")

            # 3. Missing required column detection
            det_path = tmp_root / "annotation" / "tasks" / "detector_check_sample.csv"
            det_df = pd.read_csv(det_path, encoding="utf-8", dtype=str, keep_default_na=False)
            det_df.drop(columns=["my_verdict"]).to_csv(det_path, index=False, encoding="utf-8")
            errs = validate_all(tmp_root, strict_complete=False)
            self.assertTrue(any("Missing required columns" in e for e in errs))
            det_df.to_csv(det_path, index=False, encoding="utf-8")

            # 4. Preserved source field & double_annotate modification detection
            nat_path = tmp_root / "annotation" / "tasks" / "natural_annotation_hifox.csv"
            nat_df = pd.read_csv(nat_path, encoding="utf-8", dtype=str, keep_default_na=False)
            orig_hate = nat_df.loc[0, "hate"]
            nat_df.loc[0, "hate"] = "0" if orig_hate == "1" else "1"
            nat_df.to_csv(nat_path, index=False, encoding="utf-8")
            errs = validate_all(tmp_root, strict_complete=False)
            self.assertTrue(any("Source column 'hate' was modified" in e for e in errs))
            nat_df.loc[0, "hate"] = orig_hate

            # Flip double_annotate flag -> caught
            orig_dbl = nat_df.loc[0, "double_annotate"]
            nat_df.loc[0, "double_annotate"] = "0" if orig_dbl == "1" else "1"
            nat_df.to_csv(nat_path, index=False, encoding="utf-8")
            errs = validate_all(tmp_root, strict_complete=False)
            self.assertTrue(any("double_annotate" in e for e in errs))
            nat_df.loc[0, "double_annotate"] = orig_dbl
            nat_df.to_csv(nat_path, index=False, encoding="utf-8")

            # 5. Populate all sheets validly (including Unicode/Devanagari/emoji) and test strict_complete + agreement
            for spec in TASK_SPECS:
                p = tmp_root / str(spec["target"])
                df = pd.read_csv(p, encoding="utf-8", dtype=str, keep_default_na=False)
                grp = str(spec["task_group"])
                df["annotator"] = "tester1"
                if grp == "A_natural_noise":
                    df["canonical_final"] = "यह test ठीक है"
                    if spec["double_target"]:
                        dp = tmp_root / str(spec["double_target"])
                        ddf = pd.read_csv(dp, encoding="utf-8", dtype=str, keep_default_na=False)
                        ddf["annotator"] = "tester2"
                        ddf["canonical_final"] = "यह test ठीक है"
                        ddf.loc[0, "canonical_final"] = "यह test ठीक hai"
                        ddf.to_csv(dp, index=False, encoding="utf-8")
                elif grp == "B_generator_validation":
                    df["readable"] = "yes"
                    df["meaning_preserved"] = "yes"
                    df["realistic"] = "uncertain"
                elif grp == "C_detector_validation":
                    df["my_verdict"] = "correct"
                elif grp == "D_prism_label_audit":
                    df["human_label"] = "0"
                    df["confidence"] = "high"
                elif grp == "E_spelling_variants":
                    df["is_same_lemma"] = "yes"
                    df["include_variant"] = "yes"
                    df["canonical_form"] = df["form"]
                    df["confidence"] = "medium"
                df.to_csv(p, index=False, encoding="utf-8")

            self.assertEqual(validate_all(tmp_root, strict_complete=True), [])
            sum_df, dbl_df = summarize_all(tmp_root, update_tracker=True)
            self.assertTrue((sum_df["completion_pct"] == 100.0).all())
            self.assertEqual(dbl_df["both_annotated"].tolist(), [20, 20, 20])
            self.assertEqual(dbl_df["exact_agree"].tolist(), [19, 19, 19])

    def test_reviewed_tasks_abc_complete_and_double_annotator2_unfabricated(self):
        reviewed_tasks = [
            "A1_natural_hasoc2021",
            "A2_natural_hifox",
            "A3_natural_indohatespeech",
            "B_generator_validation",
            "C_detector_validation",
        ]
        summary_df, dbl_df = summarize_all(ROOT, update_tracker=False)
        sub = summary_df[summary_df["task_id"].isin(reviewed_tasks)]
        self.assertTrue((sub["completion_pct"] == 100.0).all())
        self.assertTrue((sub["annotator"] == "ai_review_2026-12-09").all())
        # Second-annotator sheets must remain unpopulated (zero fabricated agreement)
        self.assertEqual(dbl_df["both_annotated"].tolist(), [0, 0, 0])
        for rel in [
            "detector_check_sample.csv",
            "generator_validation_sample.csv",
            "natural_annotation_hasoc2021.csv",
            "natural_annotation_hifox.csv",
            "natural_annotation_indohatespeech.csv",
            "prism_label_audit_sample.csv",
        ]:
            self.assertTrue((ROOT / "annotation" / "backups" / rel).exists())

    def test_task_d_prism_audit_populated_and_tracker_distinguishes_ai_from_human(self):
        summary_df, _ = summarize_all(ROOT, update_tracker=False)
        ai_tasks = summary_df[summary_df["annotator"].str.lower().str.startswith("ai_")]
        self.assertTrue((ai_tasks["status"] == "AI_AUDITED_NEEDS_HUMAN").all())
        d_row = summary_df[summary_df["task_id"] == "D_prism_label_audit"].iloc[0]
        self.assertEqual(int(d_row["row_count"]), 150)
        self.assertEqual(int(d_row["annotated_rows"]), 150)
        self.assertEqual(d_row["annotator"], "ai_audit_2026-12-09")
        self.assertEqual(d_row["status"], "AI_AUDITED_NEEDS_HUMAN")

        tracker_df = pd.read_csv(ROOT / "annotation" / "tracker.csv", encoding="utf-8", dtype=str, keep_default_na=False)
        tr_d = tracker_df[tracker_df["task_id"] == "D_prism_label_audit"].iloc[0]
        self.assertEqual(tr_d["status"], "AI_AUDITED_NEEDS_HUMAN")
        self.assertEqual(tr_d["annotator"], "ai_audit_2026-12-09")

        prism_df = pd.read_csv(
            ROOT / "annotation" / "tasks" / "prism_label_audit_sample.csv",
            encoding="utf-8",
            dtype=str,
            keep_default_na=False,
        )
        self.assertTrue(prism_df["notes"].str.startswith("[AI_AUDIT]").all())
        self.assertTrue((prism_df["my_label"] == "").all())


if __name__ == "__main__":
    unittest.main()
