"""Report annotation completion, annotator activity, and double-annotation agreement.

Run with:
    python annotation/scripts/summarize.py
    python annotation/scripts/summarize.py --update-tracker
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
from validate import SCHEMA_RULES


def _read_csv(path: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)


def _norm_text(val: str) -> str:
    return " ".join(val.strip().lower().split())


def summarize_all(root: pathlib.Path = ROOT, update_tracker: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute completion summary for all tasks and agreement on double-annotated sheets."""
    tracker_rows: list[dict[str, object]] = []
    dbl_rows: list[dict[str, object]] = []

    for spec in TASK_SPECS:
        task_id = str(spec["task_id"])
        group = str(spec["task_group"])
        rule = SCHEMA_RULES[group]
        ann_path = root / str(spec["target"])
        df = _read_csv(ann_path)

        req_cols = rule["required_when_annotated"]
        done_mask = pd.Series(True, index=df.index)
        for col in req_cols:
            done_mask = done_mask & (df[col].str.strip() != "")

        n_total = len(df)
        n_done = int(done_mask.sum())
        pct = round(100.0 * n_done / n_total, 2) if n_total else 0.0
        annotators = sorted({a.strip() for a in df["annotator"] if a.strip()})
        ai_only = bool(annotators) and all(a.lower().startswith("ai_") for a in annotators)
        if n_done == 0:
            status = "NOT_STARTED"
        elif n_done == n_total:
            status = "AI_AUDITED_NEEDS_HUMAN" if ai_only else "COMPLETE"
        else:
            status = "IN_PROGRESS"

        tracker_rows.append(
            {
                "task_id": task_id,
                "task_group": group,
                "source": spec["source"],
                "annotation_file": spec["target"],
                "double_annotation_file": spec["double_target"],
                "row_count": n_total,
                "annotated_rows": n_done,
                "double_annotation": spec["double_required"],
                "annotator": "; ".join(annotators),
                "status": status,
                "completion_pct": pct,
            }
        )

        if spec["double_target"]:
            dbl_path = root / str(spec["double_target"])
            dbl_df = _read_csv(dbl_path)
            p_sub = df[df["double_annotate"] == "1"][["id", "canonical_final", "annotator"]].rename(
                columns={"canonical_final": "canon_1", "annotator": "ann_1"}
            )
            d_sub = dbl_df[["id", "canonical_final", "annotator"]].rename(
                columns={"canonical_final": "canon_2", "annotator": "ann_2"}
            )
            joined = p_sub.merge(d_sub, on="id", how="inner")
            both_mask = (joined["canon_1"].str.strip() != "") & (joined["canon_2"].str.strip() != "")
            n_both = int(both_mask.sum())
            if n_both > 0:
                both = joined[both_mask]
                exact_agree = int((both["canon_1"].str.strip() == both["canon_2"].str.strip()).sum())
                norm_agree = int(
                    (both["canon_1"].map(_norm_text) == both["canon_2"].map(_norm_text)).sum()
                )
                exact_rate = round(100.0 * exact_agree / n_both, 2)
                norm_rate = round(100.0 * norm_agree / n_both, 2)
            else:
                exact_agree = 0
                norm_agree = 0
                exact_rate = float("nan")
                norm_rate = float("nan")

            dbl_rows.append(
                {
                    "task_id": task_id,
                    "double_rows": len(joined),
                    "both_annotated": n_both,
                    "exact_agree": exact_agree,
                    "exact_agree_pct": exact_rate,
                    "normalized_agree": norm_agree,
                    "normalized_agree_pct": norm_rate,
                }
            )

    summary_df = pd.DataFrame(tracker_rows)
    dbl_summary_df = pd.DataFrame(dbl_rows)

    if update_tracker:
        tracker_out = summary_df.drop(columns=["annotated_rows"])
        tracker_out.to_csv(root / "annotation" / "tracker.csv", index=False, encoding="utf-8")

    return summary_df, dbl_summary_df


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Summarize annotation completion and double-annotation agreement.")
    parser.add_argument("--update-tracker", action="store_true", help="Write updated status to annotation/tracker.csv.")
    args = parser.parse_args()

    summary_df, dbl_df = summarize_all(ROOT, update_tracker=args.update_tracker)
    print("=== ANNOTATION TASK SUMMARY ===")
    print(
        summary_df[["task_id", "row_count", "annotated_rows", "completion_pct", "status", "annotator"]].to_string(
            index=False
        )
    )
    print(
        f"\nTotal primary rows: {int(summary_df['row_count'].sum())} | "
        f"Annotated: {int(summary_df['annotated_rows'].sum())}"
    )
    if not dbl_df.empty:
        print("\n=== DOUBLE ANNOTATION AGREEMENT (TASK A) ===")
        print(dbl_df.to_string(index=False))


if __name__ == "__main__":
    main()
