"""Build data/eval/testset_manifest.csv and aligned clean Indo 2,000-row test file.

Run with:
    python -m src.eval.manifest
"""

from __future__ import annotations

import pathlib
import re
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
NOISY_DIR = ROOT / "data" / "noisy"
EVAL_DIR = ROOT / "data" / "eval"
MANIFEST_CSV = EVAL_DIR / "testset_manifest.csv"

NOISY_FILE_RE = re.compile(r"^(hifox|hasoc2021|indohatespeech)_(val|test)_(.+)_(low|medium|high)\.csv$")


def build_manifest() -> pd.DataFrame:
    """Create aligned clean Indo sample and index all clean + noisy evaluation testsets."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Create clean 2,000-row Indo testset matching the exact IDs in noisy Indo test files
    indo_ref_noisy = pd.read_csv(
        NOISY_DIR / "indohatespeech_test_elongation_low.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False
    )
    indo_full_clean = pd.read_csv(
        PROCESSED_DIR / "indohatespeech_test.csv", encoding="utf-8", dtype={"id": str}, keep_default_na=False
    )
    indo_clean_2k = indo_ref_noisy[["id"]].merge(indo_full_clean, on="id", how="inner", validate="one_to_one")
    if len(indo_clean_2k) != len(indo_ref_noisy):
        raise ValueError(f"Indo ID alignment mismatch: expected {len(indo_ref_noisy)}, got {len(indo_clean_2k)}")
    indo_clean_path = EVAL_DIR / "indohatespeech_test_clean.csv"
    indo_clean_2k.to_csv(indo_clean_path, index=False, encoding="utf-8")

    clean_specs = [
        ("hifox", "val", PROCESSED_DIR / "hifox_val.csv"),
        ("hifox", "test", PROCESSED_DIR / "hifox_test.csv"),
        ("hasoc2021", "test", PROCESSED_DIR / "hasoc2021_test.csv"),
        ("indohatespeech", "test", indo_clean_path),
    ]

    rows: list[dict[str, object]] = []
    clean_id_sets: dict[tuple[str, str], set[str]] = {}
    for ds, sp, path in clean_specs:
        df = pd.read_csv(path, encoding="utf-8", dtype={"id": str}, keep_default_na=False)
        clean_id_sets[(ds, sp)] = set(df["id"])
        rows.append(
            {
                "testset": f"{ds}-{sp}-clean",
                "path": path.relative_to(ROOT).as_posix(),
                "dataset": ds,
                "split": sp,
                "noise_type": "clean",
                "level": "clean",
                "n_rows": len(df),
                "n_changed": 0,
            }
        )

    for p in sorted(NOISY_DIR.glob("*.csv")):
        m = NOISY_FILE_RE.match(p.name)
        if not m:
            continue
        ds, sp, ntype, lvl = m.groups()
        df = pd.read_csv(p, encoding="utf-8", usecols=["id", "changed"], dtype={"id": str})
        if set(df["id"]) != clean_id_sets[(ds, sp)]:
            raise ValueError(f"ID mismatch between {p.name} and clean {ds}/{sp}")
        rows.append(
            {
                "testset": f"{ds}-{sp}-{ntype}-{lvl}",
                "path": p.relative_to(ROOT).as_posix(),
                "dataset": ds,
                "split": sp,
                "noise_type": ntype,
                "level": lvl,
                "n_rows": len(df),
                "n_changed": int(df["changed"].sum()),
            }
        )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST_CSV, index=False, encoding="utf-8")
    return manifest


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    manifest = build_manifest()
    print(f"Wrote {MANIFEST_CSV.relative_to(ROOT).as_posix()} ({len(manifest)} testsets).")
    print(manifest.groupby(["dataset", "split", "noise_type"]).size().head(20).to_string())


if __name__ == "__main__":
    main()
