"""Unit tests with hand-computed edge cases for src.eval.metrics."""

from __future__ import annotations

import math
import unittest

import numpy as np
from sklearn.metrics import f1_score

from src.eval.metrics import compute_recovery, evaluate_pair, mcnemar_test, paired_bootstrap_drop_ci


class TestEvalMetrics(unittest.TestCase):
    def test_hand_computed_metrics(self):
        # 4 samples: y_true = [1, 1, 0, 0]
        # clean pred = [1, 1, 0, 0] -> macro_f1 = 1.0
        # noisy pred = [1, 0, 1, 0] -> TP=1, FP=1, FN=1, TN=1 -> F1_1=0.5, F1_0=0.5, macro_f1=0.5
        y = np.array([1, 1, 0, 0])
        p_clean = np.array([1, 1, 0, 0])
        p_noisy = np.array([1, 0, 1, 0])

        res = evaluate_pair(y, p_noisy, p_clean, n_boot=200, boot_seed=2026)
        self.assertEqual(res["n"], 4)
        self.assertAlmostEqual(res["macro_f1"], 0.5)
        self.assertAlmostEqual(res["clean_macro_f1"], 1.0)
        self.assertAlmostEqual(res["f1_hate"], 0.5)
        self.assertAlmostEqual(res["precision_hate"], 0.5)
        self.assertAlmostEqual(res["recall_hate"], 0.5)
        self.assertAlmostEqual(res["accuracy"], 0.5)
        self.assertAlmostEqual(res["drop_abs"], 0.5)
        self.assertAlmostEqual(res["drop_rel"], 0.5)
        self.assertAlmostEqual(res["flip_rate"], 0.5)
        self.assertAlmostEqual(res["flip_hate_to_non"], 0.5)
        self.assertAlmostEqual(res["flip_non_to_hate"], 0.5)
        self.assertAlmostEqual(res["pred_hate_rate_shift_true1"], -0.5)
        self.assertAlmostEqual(res["pred_hate_rate_shift_true0"], 0.5)
        self.assertEqual(res["mcnemar_b"], 2)
        self.assertEqual(res["mcnemar_c"], 0)

    def test_identical_clean_vs_clean(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0, 1, 1, 1, 0, 0])
        res = evaluate_pair(y, p, p, n_boot=500, boot_seed=2026)
        self.assertEqual(res["drop_abs"], 0.0)
        self.assertEqual(res["drop_rel"], 0.0)
        self.assertEqual(res["drop_ci_low"], 0.0)
        self.assertEqual(res["drop_ci_high"], 0.0)
        self.assertEqual(res["flip_rate"], 0.0)
        self.assertEqual(res["flip_hate_to_non"], 0.0)
        self.assertEqual(res["flip_non_to_hate"], 0.0)
        self.assertEqual(res["pred_hate_rate_shift_true1"], 0.0)
        self.assertEqual(res["pred_hate_rate_shift_true0"], 0.0)
        self.assertEqual(res["mcnemar_exact_p"], 1.0)

    def test_mcnemar_exact_and_chi2(self):
        # b = 8 (clean ok, noisy wrong), c = 1 (clean wrong, noisy ok)
        y = np.array([1] * 10)
        p_clean = np.array([1] * 9 + [0])
        p_noisy = np.array([1] * 1 + [0] * 8 + [1])
        mc = mcnemar_test(y, p_clean, p_noisy)
        self.assertEqual(mc["mcnemar_b"], 8)
        self.assertEqual(mc["mcnemar_c"], 1)
        # Exact binomial two-sided for k=1, n=9, p=0.5 -> 2 * (1 + 9) / 512 = 20 / 512 = 0.0390625
        self.assertAlmostEqual(mc["mcnemar_exact_p"], 20.0 / 512.0, places=6)
        # Continuity-corrected chi2 stat = (|8-1|-1)^2 / 9 = 36 / 9 = 4.0 -> p < 0.05
        self.assertLess(mc["mcnemar_chi2_p"], 0.05)

    def test_recovery_and_small_denominator(self):
        # F1_clean_base=0.80, F1_noisy_base=0.60, F1_fix=0.70 -> recovery=0.5
        self.assertAlmostEqual(compute_recovery(0.70, 0.60, 0.80), 0.5)
        # Denominator < 0.01 -> NaN
        self.assertTrue(math.isnan(compute_recovery(0.80, 0.795, 0.80)))

    def test_bootstrap_matches_sklearn_reference(self):
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=80)
        pc = rng.integers(0, 2, size=80)
        pn = rng.integers(0, 2, size=80)
        lo, hi = paired_bootstrap_drop_ci(y, pc, pn, n_boot=200, seed=2026)
        obs = f1_score(y, pc, average="macro", zero_division=0) - f1_score(y, pn, average="macro", zero_division=0)
        self.assertLessEqual(lo, obs)
        self.assertGreaterEqual(hi, obs)


if __name__ == "__main__":
    unittest.main()
