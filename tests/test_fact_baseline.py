"""Verify separation and scoring of the synthetic fact comparison."""

import unittest

from experiments.fact_baseline import cases
from experiments.fact_baseline_restart import group


class ComparisonTests(unittest.TestCase):
    def test_cases(self):
        train, control, wording, combined = cases()
        prompts = [p for bank in (train, control, wording, combined) for p, _ in bank]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertEqual([v for p, v in wording], [train[0][1], train[1][1]] * 3)
        self.assertEqual([v for p, v in combined], ["3", "7", "4", "3"])
        self.assertTrue(all("Public identifier" not in p for p in prompts))

    def test_loss_cannot_be_canceled(self):
        result = group([(True, False), (False, True)], ["left", "right"])
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(result["losses"], ["left"])
        self.assertEqual(result["gains"], ["right"])
        for rows in ([], [(0, True)], [(False, False)] * 2):
            with self.assertRaises(ValueError):
                group(rows, ["a"])
