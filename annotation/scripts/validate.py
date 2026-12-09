"""Validate annotation sheets for schema, allowed values, duplicates, and source preservation.

Run with:
    python annotation/scripts/validate.py
    python annotation/scripts/validate.py --strict-complete
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "annotation" / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "annotation" / "scripts"))

from prepare_sheets import TASK_SPECS

YES_NO_UNCERTAIN = {"yes", "no", "uncertain"}
VERDICT_SET = {"correct", "incorrect", "uncertain"}
PRISM_LABEL_SET = {"0", "1", "uncertain"}
CONFIDENCE_SET = {"high", "medium", "low"}

SCHEMA_RULES = {
    "A_natural_noise": {
        "required_cols": [
            "id",
            "dataset",
            "text",
            "detectors_fired",
            "hate",
            "canonical_suggested",
            "canonical_final",
            "annotator",
            "double_annotate",
            "notes",
        ],
        "preserved_cols": ["id", "dataset", "text", "detectors_fired", "hate", "canonical_suggested", "double_annotate"],
        "key_cols": ["id"],
        "non_empty_text_cols": ["id", "text"],
        "allowed_values": {"double_annotate": {"0", "1"}},
        "required_when_annotated": ["canonical_final", "annotator"],
        "trigger_cols": ["canonical_final"],
    },
    "B_generator_validation": {
        "required_cols": [
            "id",
            "noise_type",
            "text_orig",
            "text_noisy",
            "readable",
            "meaning_preserved",
            "realistic",
            "notes",
            "annotator",
        ],
        "preserved_cols": ["id", "noise_type", "text_orig", "text_noisy"],
        "key_cols": ["id", "noise_type"],
        "non_empty_text_cols": ["id", "text_orig", "text_noisy"],
        "allowed_values": {
            "readable": YES_NO_UNCERTAIN,
            "meaning_preserved": YES_NO_UNCERTAIN,
            "realistic": YES_NO_UNCERTAIN,
        },
        "required_when_annotated": ["readable", "meaning_preserved", "realistic", "annotator"],
        "trigger_cols": ["readable", "meaning_preserved", "realistic"],
    },
    "C_detector_validation": {
        "required_cols": ["dataset", "id", "detector", "matched_span", "text", "my_verdict", "notes", "annotator"],
        "preserved_cols": ["dataset", "id", "detector", "matched_span", "text"],
        "key_cols": ["dataset", "id", "detector"],
        "non_empty_text_cols": ["id", "text"],
        "allowed_values": {"my_verdict": VERDICT_SET},
        "required_when_annotated": ["my_verdict", "annotator"],
        "trigger_cols": ["my_verdict"],
    },
    "D_prism_label_audit": {
        "required_cols": [
            "dataset",
            "split",
            "id",
            "text",
            "label_original",
            "my_label",
            "human_label",
            "annotator",
            "confidence",
            "notes",
        ],
        "preserved_cols": ["dataset", "split", "id", "text", "label_original", "my_label"],
        "key_cols": ["id"],
        "non_empty_text_cols": ["id", "text"],
        "allowed_values": {
            "human_label": PRISM_LABEL_SET,
            "confidence": CONFIDENCE_SET,
        },
        "required_when_annotated": ["human_label", "annotator", "confidence"],
        "trigger_cols": ["human_label", "confidence"],
    },
    "E_spelling_variants": {
        "required_cols": [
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
        ],
        "preserved_cols": ["group_id", "form", "freq", "share_in_group", "edit_dist", "source"],
        "key_cols": ["group_id", "form"],
        "non_empty_text_cols": ["group_id", "form"],
        "allowed_values": {
            "is_same_lemma": YES_NO_UNCERTAIN,
            "include_variant": YES_NO_UNCERTAIN,
            "confidence": CONFIDENCE_SET,
        },
        "required_when_annotated": ["is_same_lemma", "include_variant", "annotator", "confidence"],
        "trigger_cols": ["is_same_lemma", "include_variant", "canonical_form", "confidence"],
    },
}


def _read_csv(path: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)


def validate_all(root: pathlib.Path = ROOT, strict_complete: bool = False) -> list[str]:
    """Validate all annotation sheets against source CSVs and schema rules; return list of errors."""
    errors: list[str] = []

    for spec in TASK_SPECS:
        task_id = str(spec["task_id"])
        group = str(spec["task_group"])
        rule = SCHEMA_RULES[group]
        src_path = root / str(spec["source"])
        ann_path = root / str(spec["target"])

        if not src_path.exists():
            errors.append(f"[{task_id}] Missing source file: {src_path}")
            continue
        if not ann_path.exists():
            errors.append(f"[{task_id}] Missing annotation file: {ann_path}")
            continue

        src_df = _read_csv(src_path)
        ann_df = _read_csv(ann_path)

        # 1. Required columns
        missing_cols = [c for c in rule["required_cols"] if c not in ann_df.columns]
        if missing_cols:
            errors.append(f"[{task_id}] Missing required columns: {missing_cols}")
            continue

        # 2. Row count & source preservation
        if len(ann_df) != len(src_df):
            errors.append(f"[{task_id}] Row count mismatch: expected {len(src_df)}, got {len(ann_df)}")
        else:
            for col in rule["preserved_cols"]:
                if col not in src_df.columns:
                    errors.append(f"[{task_id}] Source column {col!r} absent in {src_path}")
                    continue
                if not ann_df[col].equals(src_df[col]):
                    errors.append(f"[{task_id}] Source column {col!r} was modified in {spec['target']}")

        # 3. Missing required ID/text fields
        for col in rule["non_empty_text_cols"]:
            empty_cnt = int((ann_df[col].str.strip() == "").sum())
            if empty_cnt > 0:
                errors.append(f"[{task_id}] Column {col!r} has {empty_cnt} empty values")

        # 4. Duplicate keys
        dups = int(ann_df.duplicated(subset=rule["key_cols"]).sum())
        if dups > 0:
            errors.append(f"[{task_id}] Found {dups} duplicate keys on {rule['key_cols']}")

        # 5. Allowed values on non-empty fields
        for col, allowed in rule["allowed_values"].items():
            non_empty = ann_df[col][ann_df[col].str.strip() != ""]
            bad = sorted(set(non_empty) - allowed)
            if bad:
                errors.append(f"[{task_id}] Invalid values in {col!r}: {bad} (allowed: {sorted(allowed)})")

        # 6. Partial-row consistency & strict completeness
        trig_mask = pd.Series(False, index=ann_df.index)
        for col in rule["trigger_cols"]:
            trig_mask = trig_mask | (ann_df[col].str.strip() != "")

        if strict_complete:
            for col in rule["required_when_annotated"]:
                missing_n = int((ann_df[col].str.strip() == "").sum())
                if missing_n > 0:
                    errors.append(f"[{task_id}] Incomplete annotations: {missing_n} rows missing {col!r}")
        else:
            started_rows = ann_df[trig_mask]
            if not started_rows.empty:
                for col in rule["required_when_annotated"]:
                    missing_n = int((started_rows[col].str.strip() == "").sum())
                    if missing_n > 0:
                        errors.append(
                            f"[{task_id}] {missing_n} started row(s) are missing required field {col!r}"
                        )

        if group == "E_spelling_variants":
            inc_yes = ann_df[ann_df["include_variant"].str.strip() == "yes"]
            empty_canon = int((inc_yes["canonical_form"].str.strip() == "").sum())
            if empty_canon > 0:
                errors.append(f"[{task_id}] {empty_canon} row(s) have include_variant=='yes' with empty canonical_form")

        # 7. Double-annotation consistency for Task A
        if group == "A_natural_noise":
            n_dbl = int((ann_df["double_annotate"] == "1").sum())
            if n_dbl != 20:
                errors.append(f"[{task_id}] Expected 20 double_annotate==1 rows, found {n_dbl}")
            dbl_rel = str(spec["double_target"])
            dbl_path = root / dbl_rel
            if not dbl_path.exists():
                errors.append(f"[{task_id}] Missing double-annotation file: {dbl_rel}")
            else:
                dbl_df = _read_csv(dbl_path)
                expected_ids = set(ann_df.loc[ann_df["double_annotate"] == "1", "id"])
                if len(dbl_df) != 20 or set(dbl_df["id"]) != expected_ids:
                    errors.append(
                        f"[{task_id}] Double-annotation sheet IDs do not match the 20 double_annotate==1 rows"
                    )
                else:
                    merged = ann_df[ann_df["double_annotate"] == "1"][
                        ["id", "text", "detectors_fired", "hate", "canonical_suggested"]
                    ].merge(
                        dbl_df[["id", "text", "detectors_fired", "hate", "canonical_suggested"]],
                        on="id",
                        suffixes=("_p", "_d"),
                    )
                    for col in ["text", "detectors_fired", "hate", "canonical_suggested"]:
                        if not merged[f"{col}_p"].equals(merged[f"{col}_d"]):
                            errors.append(f"[{task_id}] Double-annotation source column {col!r} mismatch")

                for col in ["canonical_final"]:
                    d_trig = dbl_df[col].str.strip() != ""
                    if strict_complete and int(d_trig.sum()) != len(dbl_df):
                        errors.append(f"[{task_id}] Double-annotation sheet incomplete ({int(d_trig.sum())}/{len(dbl_df)})")
                    elif int(d_trig.sum()) > 0:
                        d_miss_ann = int((dbl_df.loc[d_trig, "annotator"].str.strip() == "").sum())
                        if d_miss_ann > 0:
                            errors.append(f"[{task_id}] Double-annotation sheet has {d_miss_ann} row(s) missing annotator")

    return errors


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Validate annotation sheets under annotation/.")
    parser.add_argument("--strict-complete", action="store_true", help="Require 100%% of rows to be annotated.")
    args = parser.parse_args()

    errors = validate_all(ROOT, strict_complete=args.strict_complete)
    if errors:
        print(f"VALIDATION FAILED ({len(errors)} errors):")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    mode = "strict-complete" if args.strict_complete else "schema-and-integrity"
    print(f"VALIDATION PASSED ({mode}): all {len(TASK_SPECS)} annotation tasks verified.")


if __name__ == "__main__":
    main()
