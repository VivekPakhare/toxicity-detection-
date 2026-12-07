"""Train classical TF-IDF + LogisticRegression baselines and export manifest predictions.

Run with:
    python -m src.train.classical
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.utils.seed import set_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
PROCESSED_DIR = ROOT / "data" / "processed"
NOISY_DIR = ROOT / "data" / "noisy"
MANIFEST_CSV = ROOT / "data" / "eval" / "testset_manifest.csv"
PREDS_DIR = ROOT / "results" / "preds"

C_GRID = [0.1, 1.0, 10.0]


def _make_pipeline(model_name: str, c_val: float, seed: int) -> Pipeline:
    """Build TF-IDF (word or char_wb) + balanced LogisticRegression pipeline."""
    if model_name == "tfidfword":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    elif model_name == "tfidfchar":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)
    else:
        raise ValueError(f"Unknown classical model: {model_name!r}")
    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)
    return Pipeline([("vec", vec), ("clf", clf)])


def _load_training_data(regime: str) -> tuple[pd.Series, pd.Series]:
    """Load HiFoX train clean or augmented (clean + noisy copy) training data."""
    clean_df = pd.read_csv(PROCESSED_DIR / "hifox_train.csv", encoding="utf-8", keep_default_na=False)
    if regime == "clean":
        return clean_df["text"], clean_df["hate"].astype(int)
    if regime == "augA":
        aug_df = pd.read_csv(NOISY_DIR / "hifox_train_augA.csv", encoding="utf-8", keep_default_na=False)
    elif regime == "augAll":
        aug_df = pd.read_csv(NOISY_DIR / "hifox_train_augAll.csv", encoding="utf-8", keep_default_na=False)
    else:
        raise ValueError(f"Unknown training regime: {regime!r}")

    texts = pd.concat([clean_df["text"], aug_df["text_noisy"]], ignore_index=True)
    labels = pd.concat([clean_df["hate"].astype(int), aug_df["hate"].astype(int)], ignore_index=True)
    return texts, labels


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["seeds"][0])  # 13
    set_seed(seed)

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    val_clean = pd.read_csv(PROCESSED_DIR / "hifox_val.csv", encoding="utf-8", keep_default_na=False)
    x_val = val_clean["text"]
    y_val = val_clean["hate"].astype(int).to_numpy()

    manifest = pd.read_csv(MANIFEST_CSV, encoding="utf-8")
    # Preload manifest datasets once so 6 trained models reuse them cleanly
    testsets_cache: list[tuple[str, pd.Series, pd.Series, pd.Series]] = []
    for r in manifest.itertuples():
        df = pd.read_csv(ROOT / r.path, encoding="utf-8", dtype={"id": str}, keep_default_na=False)
        text_col = "text_noisy" if "text_noisy" in df.columns else "text"
        testsets_cache.append((r.testset, df["id"], df[text_col], df["hate"].astype(int)))

    total_written = 0
    for model_name in ["tfidfword", "tfidfchar"]:
        for regime in ["clean", "augA", "augAll"]:
            x_train, y_train = _load_training_data(regime)
            best_c = C_GRID[0]
            best_f1 = -1.0
            best_pipe = None
            for c_val in C_GRID:
                pipe = _make_pipeline(model_name, c_val, seed)
                pipe.fit(x_train, y_train)
                val_pred = pipe.predict(x_val)
                f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
                if f1 > best_f1:
                    best_f1 = f1
                    best_c = c_val
                    best_pipe = pipe

            print(f"[{model_name} | {regime}] best_C={best_c} (HiFoX val clean macro_f1={best_f1:.4f})")
            assert best_pipe is not None

            for ts_name, ids, texts, labels in testsets_cache:
                probs = best_pipe.predict_proba(texts)[:, 1]
                preds = (probs >= 0.5).astype(int)
                out_df = pd.DataFrame(
                    {
                        "id": ids.values,
                        "prob_hate": probs.round(6),
                        "pred": preds,
                        "label": labels.values,
                    }
                )
                fname = f"{model_name}__{regime}__none__{seed}__{ts_name}.csv"
                out_df.to_csv(PREDS_DIR / fname, index=False, encoding="utf-8")
                total_written += 1

    print(f"Wrote {total_written} prediction files to {PREDS_DIR.relative_to(ROOT).as_posix()}/.")


if __name__ == "__main__":
    main()
