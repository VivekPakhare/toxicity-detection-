"""Prepare annotation-ready CSV copies under annotation/ without modifying source files.

Run with:
    python annotation/scripts/prepare_sheets.py
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
ANNOTATION_DIR = ROOT / "annotation"
TASKS_DIR = ANNOTATION_DIR / "tasks"
DOUBLE_DIR = ANNOTATION_DIR / "double_annotation"
TRACKER_CSV = ANNOTATION_DIR / "tracker.csv"

TASK_SPECS = [
    {
        "task_id": "A1_natural_hasoc2021",
        "task_group": "A_natural_noise",
        "source": "data/noise/natural_annotation_hasoc2021.csv",
        "target": "annotation/tasks/natural_annotation_hasoc2021.csv",
        "double_target": "annotation/double_annotation/natural_annotation_hasoc2021_annotator2.csv",
        "double_required": "yes (20 rows)",
    },
    {
        "task_id": "A2_natural_hifox",
        "task_group": "A_natural_noise",
        "source": "data/noise/natural_annotation_hifox.csv",
        "target": "annotation/tasks/natural_annotation_hifox.csv",
        "double_target": "annotation/double_annotation/natural_annotation_hifox_annotator2.csv",
        "double_required": "yes (20 rows)",
    },
    {
        "task_id": "A3_natural_indohatespeech",
        "task_group": "A_natural_noise",
        "source": "data/noise/natural_annotation_indohatespeech.csv",
        "target": "annotation/tasks/natural_annotation_indohatespeech.csv",
        "double_target": "annotation/double_annotation/natural_annotation_indohatespeech_annotator2.csv",
        "double_required": "yes (20 rows)",
    },
    {
        "task_id": "B_generator_validation",
        "task_group": "B_generator_validation",
        "source": "results/noise/generator_validation_sample.csv",
        "target": "annotation/tasks/generator_validation_sample.csv",
        "double_target": "",
        "double_required": "optional",
    },
    {
        "task_id": "C_detector_validation",
        "task_group": "C_detector_validation",
        "source": "results/noise/detector_check_sample.csv",
        "target": "annotation/tasks/detector_check_sample.csv",
        "double_target": "",
        "double_required": "optional",
    },
    {
        "task_id": "D_prism_label_audit",
        "task_group": "D_prism_label_audit",
        "source": "results/data_analysis/prism_label_audit_sample.csv",
        "target": "annotation/tasks/prism_label_audit_sample.csv",
        "double_target": "",
        "double_required": "optional",
    },
    {
        "task_id": "E1_variants_hasoc2021",
        "task_group": "E_spelling_variants",
        "source": "results/noise/variant_candidates_v2_hasoc2021.csv",
        "target": "annotation/tasks/variant_candidates_v2_hasoc2021.csv",
        "double_target": "",
        "double_required": "optional",
    },
    {
        "task_id": "E2_variants_hifox",
        "task_group": "E_spelling_variants",
        "source": "results/noise/variant_candidates_v2_hifox.csv",
        "target": "annotation/tasks/variant_candidates_v2_hifox.csv",
        "double_target": "",
        "double_required": "optional",
    },
    {
        "task_id": "E3_variants_indohatespeech",
        "task_group": "E_spelling_variants",
        "source": "results/noise/variant_candidates_v2_indohatespeech.csv",
        "target": "annotation/tasks/variant_candidates_v2_indohatespeech.csv",
        "double_target": "",
        "double_required": "optional",
    },
    {
        "task_id": "E4_variants_prism",
        "task_group": "E_spelling_variants",
        "source": "results/noise/variant_candidates_v2_prism.csv",
        "target": "annotation/tasks/variant_candidates_v2_prism.csv",
        "double_target": "",
        "double_required": "optional",
    },
]


def _read_csv(path: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)


def _ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = ""
    return out


def prepare_all(root: pathlib.Path = ROOT, force: bool = False) -> list[dict[str, object]]:
    """Create annotation CSV copies and tracker without touching source files."""
    tasks_dir = root / "annotation" / "tasks"
    double_dir = root / "annotation" / "double_annotation"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    double_dir.mkdir(parents=True, exist_ok=True)

    tracker_rows: list[dict[str, object]] = []

    for spec in TASK_SPECS:
        src_path = root / str(spec["source"])
        dst_path = root / str(spec["target"])
        if not src_path.exists():
            raise FileNotFoundError(f"Missing source annotation file: {src_path}")

        df = _read_csv(src_path)
        group = str(spec["task_group"])

        if group == "A_natural_noise":
            out_df = _ensure_columns(df, ["canonical_final", "annotator", "double_annotate", "notes"])
        elif group == "B_generator_validation":
            out_df = _ensure_columns(df, ["readable", "meaning_preserved", "realistic", "notes", "annotator"])
            out_df = out_df[
                ["id", "noise_type", "text_orig", "text_noisy", "readable", "meaning_preserved", "realistic", "notes", "annotator"]
            ]
        elif group == "C_detector_validation":
            out_df = _ensure_columns(df, ["my_verdict", "notes", "annotator"])
            out_df = out_df[["dataset", "id", "detector", "matched_span", "text", "my_verdict", "notes", "annotator"]]
        elif group == "D_prism_label_audit":
            out_df = _ensure_columns(df, ["human_label", "annotator", "confidence", "notes"])
            out_df = out_df[
                ["dataset", "split", "id", "text", "label_original", "my_label", "human_label", "annotator", "confidence", "notes"]
            ]
        elif group == "E_spelling_variants":
            out_df = _ensure_columns(
                df, ["is_same_lemma", "canonical_form", "include_variant", "annotator", "confidence", "notes"]
            )
            out_df = out_df[
                [
                    "group_id",
                    "form",
                    "freq",
                    "share_in_group",
                    "edit_dist",
                    "source",
                    "is_same_lemma",
                    "canonical_form",
                    "include_variant",
                    "annotator",
                    "confidence",
                    "notes",
                ]
            ]
        else:
            raise ValueError(f"Unknown task group: {group!r}")

        if not dst_path.exists() or force:
            out_df.to_csv(dst_path, index=False, encoding="utf-8")

        if spec["double_target"]:
            dbl_path = root / str(spec["double_target"])
            dbl_df = out_df[out_df["double_annotate"] == "1"].copy()
            dbl_df["canonical_final"] = ""
            dbl_df["annotator"] = ""
            dbl_df["notes"] = ""
            if not dbl_path.exists() or force:
                dbl_df.to_csv(dbl_path, index=False, encoding="utf-8")

        tracker_rows.append(
            {
                "task_id": spec["task_id"],
                "task_group": group,
                "source": spec["source"],
                "annotation_file": spec["target"],
                "double_annotation_file": spec["double_target"],
                "row_count": len(out_df),
                "double_annotation": spec["double_required"],
                "annotator": "",
                "status": "NOT_STARTED",
                "completion_pct": 0.0,
            }
        )

    tracker_path = root / "annotation" / "tracker.csv"
    if not tracker_path.exists() or force:
        pd.DataFrame(tracker_rows).to_csv(tracker_path, index=False, encoding="utf-8")
    return tracker_rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Prepare annotation sheets under annotation/.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing annotation copies and tracker.")
    args = parser.parse_args()

    rows = prepare_all(ROOT, force=args.force)
    total_rows = sum(int(r["row_count"]) for r in rows)
    print(f"Prepared {len(rows)} annotation sheets ({total_rows} primary rows) under annotation/.")


if __name__ == "__main__":
    main()
