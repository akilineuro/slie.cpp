import unittest

from experiments.planner_eval import changes


class PairedMetrics(unittest.TestCase):
    def test_swapped_answers_do_not_cancel(self):
        a = {"ok": True, "nll": 0.1}
        b = {"ok": False, "nll": 2.0}
        before = {"B_unseen": [a, b, a, b]}
        after = {"B_unseen": [a, a, b, b]}
        metrics = changes(before, after)["B_unseen"]
        self.assertEqual(metrics["wins"], [1])
        self.assertEqual(metrics["losses"], [2])
        self.assertEqual(metrics["both"], 1)
        self.assertEqual(metrics["delta_nll"], 0)

    def test_mismatched_pairs_rejected(self):
        original = {"general": [{"case": "a", "ok": True}]}
        for other in ({}, {"general": []}, {"general": [{"case": "b", "ok": True}]}):
            with self.assertRaises(ValueError):
                changes(original, other)
