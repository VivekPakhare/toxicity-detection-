"""Load and process the Mathur et al. 2018 (ALW2) Hinglish profanity lexicon.

Run with:
    python -m src.data.lexicon
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATHS_CONFIG = ROOT / "configs" / "paths.yaml"
OUTPUT_CSV = ROOT / "data" / "processed" / "lexicon_mathur2018.csv"


def _default_lexicon_path() -> pathlib.Path:
    """Resolve Hinglish_Profanity_List.csv from configs/paths.yaml."""
    cfg = yaml.safe_load(PATHS_CONFIG.read_text(encoding="utf-8"))
    return ROOT / cfg["resources"]["mathur2018_profanity"] / "Hinglish_Profanity_List.csv"


def load_profanity_lexicon(path: pathlib.Path | str | None = None) -> pd.DataFrame:
    """Read Hinglish_Profanity_List.csv (cp1252, no header), normalize whitespace/case, keep & report duplicates."""
    csv_path = pathlib.Path(path) if path is not None else _default_lexicon_path()
    df = pd.read_csv(
        csv_path,
        encoding="cp1252",
        header=None,
        names=["word", "gloss", "severity"],
        dtype=str,
        keep_default_na=False,
    )
    df["word"] = df["word"].str.strip().str.lower()
    df["gloss"] = df["gloss"].str.strip().str.lower()
    df["severity"] = df["severity"].str.strip().str.lower().astype(int)

    dups = df[df.duplicated("word", keep=False)].sort_values("word")
    if not dups.empty:
        print(f"Duplicate words found ({dups['word'].nunique()} words, {len(dups)} rows; kept):")
        for word, grp in dups.groupby("word", sort=True):
            entries = [f"(gloss={r.gloss!r}, severity={r.severity})" for r in grp.itertuples()]
            print(f"  - {word}: {', '.join(entries)}")
    return df


def build_lexicon_table(df: pd.DataFrame) -> pd.DataFrame:
    """Group spellings by gloss into deterministic variant_group_id and add empty canonical column."""
    out = df.copy()
    gloss_to_id = {g: idx for idx, g in enumerate(sorted(out["gloss"].unique()), start=1)}
    out["variant_group_id"] = out["gloss"].map(gloss_to_id)
    out["canonical"] = ""
    return out[["word", "gloss", "severity", "variant_group_id", "canonical"]]


def main() -> None:
    """Load lexicon, write data/processed/lexicon_mathur2018.csv, and print summary metrics."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    raw_df = load_profanity_lexicon()
    processed_df = build_lexicon_table(raw_df)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    vg_counts = processed_df.groupby("variant_group_id")["word"].nunique()
    multi_spelling_groups = int((vg_counts > 1).sum())

    sev_by_gloss = processed_df.groupby("gloss")["severity"].agg(lambda s: sorted(set(s)))
    inconsistent_sev = sev_by_gloss[sev_by_gloss.map(len) > 1]

    print(f"\nSaved: {OUTPUT_CSV.relative_to(ROOT).as_posix()}")
    print(f"Row count: {len(processed_df)}")
    print(f"Unique words: {processed_df['word'].nunique()}")
    print(f"Variant groups (unique glosses): {len(vg_counts)}")
    print(f"Variant groups with >1 spelling: {multi_spelling_groups}")
    print(f"Glosses with inconsistent severity scores ({len(inconsistent_sev)}):")
    for gloss, sevs in inconsistent_sev.items():
        print(f"  - {gloss}: {sevs}")


if __name__ == "__main__":
    main()
