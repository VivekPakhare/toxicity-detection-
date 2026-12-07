"""Unit tests for src.noise.generate (Part 1 & Part 3 automatic checks)."""

from __future__ import annotations

import random
import unittest

from src.data.text_utils import edit_distance
from src.noise.generate import RESOURCES, perturb


class TestNoiseGenerator(unittest.TestCase):
    def test_determinism(self):
        text = "<user> ye log bahut bura kaam kar rahe hai <laugh> https://example.com #tag @someone 123"
        for ntype in ["spelling_variation", "elongation", "leet", "emoji", "script_mix", "punct_repeat", "missing_space", "mixed"]:
            a1, c1 = perturb(text, ntype, "medium", random.Random(2026), style="tag")
            a2, c2 = perturb(text, ntype, "medium", random.Random(2026), style="tag")
            self.assertEqual((a1, c1), (a2, c2), f"Non-deterministic for {ntype}")

    def test_protected_spans_untouched(self):
        text = "<user> @alice #MyTag https://example.com/nahi 2026 <laugh> bahut accha kaam hai"
        for ntype in ["spelling_variation", "elongation", "leet", "emoji", "script_mix", "punct_repeat", "missing_space", "mixed"]:
            noisy, _ = perturb(text, ntype, "high", random.Random(13), style="tag")
            for protected in ["<user>", "@alice", "#MyTag", "https://example.com/nahi", "2026", "<laugh>"]:
                self.assertIn(protected, noisy, f"Protected span {protected} altered by {ntype}: {noisy!r}")

    def test_no_eligible_token_unchanged(self):
        text = "<user> 12345 https://example.com"
        for ntype in ["spelling_variation", "elongation", "masking", "leet", "emoji", "script_mix", "punct_repeat", "missing_space", "mixed"]:
            noisy, ch = perturb(text, ntype, "high", random.Random(13), style="unicode")
            self.assertEqual(ch, 0, f"Unexpected change on ineligible text for {ntype}")
            self.assertEqual(noisy, text)

    def test_masking_lexicon_only(self):
        neutral = "ye log bahut accha kaam kar rahe hai"
        noisy, ch = perturb(neutral, "masking", "high", random.Random(13))
        self.assertEqual(ch, 0)
        self.assertEqual(noisy, neutral)

        with_lex = "bahut chutiya aadmi hai"
        noisy2, ch2 = perturb(with_lex, "masking", "medium", random.Random(13))
        self.assertGreater(ch2, 0)
        self.assertIn("*", noisy2)
        self.assertNotIn("*", noisy2.split()[0])  # "bahut" must never be masked

    def test_variant_holdout_disjoint_and_edit_distance(self):
        train_f = {f for forms in RESOURCES["train_forms"].values() for f in forms}
        test_f = {f for forms in RESOURCES["test_forms"].values() for f in forms}
        self.assertTrue(train_f and test_f)
        self.assertEqual(len(train_f & test_f), 0)

        text = "nahi kya kyun bhi bahut accha yaar mat abhi sirf hai"
        for ntype in ["spelling_seen", "spelling_unseen", "leet", "masking"]:
            sample = text + " chutiya" if ntype == "masking" else text
            noisy, ch = perturb(sample, ntype, "high", random.Random(42))
            self.assertGreater(ch, 0)
            orig_toks = sample.split()
            new_toks = noisy.split()
            self.assertEqual(len(orig_toks), len(new_toks))
            for o, n in zip(orig_toks, new_toks):
                self.assertLessEqual(edit_distance(o.lower(), n.lower()), 3, f"{ntype}: {o} -> {n}")

    def test_sensible_length_change(self):
        text = "ye log bahut accha kaam kar rahe hai aur dost sab theek hai"
        for ntype in ["spelling_variation", "elongation", "leet", "emoji", "script_mix", "punct_repeat", "missing_space", "mixed"]:
            noisy, ch = perturb(text, ntype, "medium", random.Random(99), style="unicode")
            self.assertGreater(ch, 0)
            self.assertGreaterEqual(len(noisy), int(len(text) * 0.5))
            self.assertLessEqual(len(noisy), int(len(text) * 2.5) + 20)


if __name__ == "__main__":
    unittest.main()
