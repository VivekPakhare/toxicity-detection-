"""Evaluation metrics, paired bootstrap CIs, McNemar tests, and recovery calculations."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def _macro_f1_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray) -> np.ndarray:
    """Vectorized binary macro-F1 matching sklearn's `f1_score(..., average='macro', zero_division=0)`."""
    d1 = 2 * tp + fp + fn
    f1_1 = np.where(d1 > 0, (2 * tp) / np.where(d1 > 0, d1, 1), 0.0)
    d0 = 2 * tn + fn + fp
    f1_0 = np.where(d0 > 0, (2 * tn) / np.where(d0 > 0, d0, 1), 0.0)
    has_1 = (tp + fp + fn) > 0
    has_0 = (tn + fp + fn) > 0
    denom = has_1.astype(int) + has_0.astype(int)
    return np.where(denom > 0, (f1_1 * has_1 + f1_0 * has_0) / np.where(denom > 0, denom, 1), 0.0)


def paired_bootstrap_drop_ci(
    y_true: np.ndarray,
    pred_clean: np.ndarray,
    pred_noisy: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
) -> tuple[float, float]:
    """Compute paired bootstrap 95% CI for drop_abs = macro_f1(clean) - macro_f1(noisy)."""
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan")
    if np.array_equal(pred_clean, pred_noisy):
        return 0.0, 0.0

    states = (y_true.astype(int) << 2) | (pred_clean.astype(int) << 1) | pred_noisy.astype(int)
    counts = np.bincount(states, minlength=8)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, counts / n, size=n_boot)

    # Clean counts: pred_clean bit is bit 1 (states 2,3,6,7)
    tp_c = draws[:, 6] + draws[:, 7]
    fp_c = draws[:, 2] + draws[:, 3]
    fn_c = draws[:, 4] + draws[:, 5]
    tn_c = draws[:, 0] + draws[:, 1]
    f1_c = _macro_f1_from_counts(tp_c, fp_c, fn_c, tn_c)

    # Noisy counts: pred_noisy bit is bit 0 (states 1,3,5,7)
    tp_n = draws[:, 5] + draws[:, 7]
    fp_n = draws[:, 1] + draws[:, 3]
    fn_n = draws[:, 4] + draws[:, 6]
    tn_n = draws[:, 0] + draws[:, 2]
    f1_n = _macro_f1_from_counts(tp_n, fp_n, fn_n, tn_n)

    drops = f1_c - f1_n
    lo, hi = np.percentile(drops, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_test(y_true: np.ndarray, pred_clean: np.ndarray, pred_noisy: np.ndarray) -> dict[str, float]:
    """Compute McNemar discordant counts, exact binomial p-value, and continuity-corrected chi2 p-value."""
    c_ok = pred_clean == y_true
    n_ok = pred_noisy == y_true
    b = int(np.sum(c_ok & ~n_ok))  # clean correct, noisy wrong
    c = int(np.sum(~c_ok & n_ok))  # clean wrong, noisy correct
    total = b + c
    if total == 0:
        return {"mcnemar_b": 0, "mcnemar_c": 0, "mcnemar_exact_p": 1.0, "mcnemar_chi2_p": 1.0}

    exact_p = float(binomtest(min(b, c), total, 0.5, alternative="two-sided").pvalue)
    diff = abs(b - c)
    if diff <= 1:
        chi2_p = 1.0
    else:
        stat = ((diff - 1.0) ** 2) / total
        chi2_p = float(chi2.sf(stat, df=1))
    return {
        "mcnemar_b": b,
        "mcnemar_c": c,
        "mcnemar_exact_p": exact_p,
        "mcnemar_chi2_p": chi2_p,
    }


def compute_recovery(
    f1_fix: float,
    f1_noisy_base: float,
    f1_clean_base: float,
    min_denom: float = 0.01,
) -> float:
    """Compute relative recovery = (F1_fix - F1_noisy_base) / (F1_clean_base - F1_noisy_base)."""
    denom = f1_clean_base - f1_noisy_base
    if denom < min_denom:
        return float("nan")
    return (f1_fix - f1_noisy_base) / denom


def evaluate_pair(
    y_true: np.ndarray,
    pred_noisy: np.ndarray,
    pred_clean: np.ndarray,
    n_boot: int = 1000,
    boot_seed: int = 2026,
) -> dict[str, float]:
    """Compute all binary classification, robustness drop, flip, and shift metrics for one subset."""
    y_true = np.asarray(y_true, dtype=int)
    pred_noisy = np.asarray(pred_noisy, dtype=int)
    pred_clean = np.asarray(pred_clean, dtype=int)
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot evaluate empty subset.")

    macro_f1 = float(f1_score(y_true, pred_noisy, average="macro", zero_division=0))
    clean_macro_f1 = float(f1_score(y_true, pred_clean, average="macro", zero_division=0))
    f1_hate = float(f1_score(y_true, pred_noisy, pos_label=1, zero_division=0))
    prec_hate = float(precision_score(y_true, pred_noisy, pos_label=1, zero_division=0))
    rec_hate = float(recall_score(y_true, pred_noisy, pos_label=1, zero_division=0))
    acc = float(accuracy_score(y_true, pred_noisy))

    drop_abs = clean_macro_f1 - macro_f1
    drop_rel = (drop_abs / clean_macro_f1) if clean_macro_f1 > 0 else float("nan")
    ci_lo, ci_hi = paired_bootstrap_drop_ci(y_true, pred_clean, pred_noisy, n_boot=n_boot, seed=boot_seed)

    flip_rate = float(np.mean(pred_clean != pred_noisy))
    c_hate = pred_clean == 1
    c_non = pred_clean == 0
    flip_h2n = float(np.mean(pred_noisy[c_hate] == 0)) if np.any(c_hate) else float("nan")
    flip_n2h = float(np.mean(pred_noisy[c_non] == 1)) if np.any(c_non) else float("nan")

    t1 = y_true == 1
    t0 = y_true == 0
    shift_1 = float(np.mean(pred_noisy[t1] == 1) - np.mean(pred_clean[t1] == 1)) if np.any(t1) else float("nan")
    shift_0 = float(np.mean(pred_noisy[t0] == 1) - np.mean(pred_clean[t0] == 1)) if np.any(t0) else float("nan")

    mc = mcnemar_test(y_true, pred_clean, pred_noisy)

    return {
        "n": int(n),
        "macro_f1": macro_f1,
        "clean_macro_f1": clean_macro_f1,
        "f1_hate": f1_hate,
        "precision_hate": prec_hate,
        "recall_hate": rec_hate,
        "accuracy": acc,
        "drop_abs": drop_abs,
        "drop_rel": drop_rel,
        "drop_ci_low": ci_lo,
        "drop_ci_high": ci_hi,
        "flip_rate": flip_rate,
        "flip_hate_to_non": flip_h2n,
        "flip_non_to_hate": flip_n2h,
        "pred_hate_rate_shift_true1": shift_1,
        "pred_hate_rate_shift_true0": shift_0,
        **mc,
    }
