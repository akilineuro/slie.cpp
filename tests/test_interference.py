import math
import unittest
from dataclasses import asdict

from slie_cpp.evaluation.interference import Shift, at_risk, contrast, explain, forecast

from experiments.interference_capture import calibration
from experiments.interference_holdout import confusion, questions


class Interference(unittest.TestCase):
    def test_prior_only(self):
        self.assertTrue(at_risk(1, True, -2))
        self.assertTrue(at_risk(-1, False, 2))
        self.assertFalse(at_risk(3, True, -2))
        self.assertFalse(at_risk(-3, False, 2))
        with self.assertRaises(ValueError):
            at_risk(-1, True, 2)
        with self.assertRaises(ValueError):
            at_risk(1, True, math.nan)

    def test_shift(self):
        s = Shift()
        with self.assertRaises(ValueError):
            s.summary()
        for _ in range(5000):
            s.observe(1, 0)
            s.observe(2, 3)
        self.assertEqual(s.summary(), {"count": 10000, "mean": s.mean, "sd": 1})
        self.assertAlmostEqual(s.mean, 0)
        self.assertEqual(set(asdict(s)), {"mean", "squared", "count"})
        for x in (math.inf, math.nan, True):
            with self.assertRaises(ValueError):
                s.observe(x, 0)
        self.assertEqual(s.count, 10000)

    def test_center_and_sensitivity(self):
        initial = [1, -1]
        after = [-1, -3]
        report = explain(initial, after)
        self.assertEqual(report["losses"]["center"], 1)
        self.assertEqual(report["after"]["ordered"], 1)
        self.assertEqual(report["after"]["straddling"], 0)
        self.assertEqual(report["after"]["separation"], 1)
        self.assertEqual(explain(initial, [-1, 1])["losses"]["separation"], 2)
        self.assertEqual(explain(initial, [-0.3, -1.3])["losses"]["joint"], 1)
        self.assertEqual(explain(initial, [-4, -1])["losses"]["either"], 1)
        self.assertEqual(explain(initial, [3, 1])["losses"]["center"], 1)

    def test_invalid_contrast(self):
        for bad in ([], [1], [1, math.nan]):
            with self.assertRaises(ValueError):
                contrast(bad)
        with self.assertRaises(ValueError):
            explain([1, -1], [1, -1, 2, -2])

    def test_other_winner(self):
        before = [{"gap": 1, "top": 1}, {"gap": -1, "top": 2}, {"gap": 1, "top": 1}]
        after = [{"top": 2}, {"top": 3}, {"top": 2}]
        self.assertEqual(
            forecast(before, after, [1, 2, 2], [1, 2], -2),
            {"tp": 1, "fp": 0, "fn": 1, "tn": 0, "other_losses": 1},
        )
        with self.assertRaises(ValueError):
            forecast(before, after, [1, 2, 3], [1, 2], -2)

    def test_holdout(self):
        self.assertEqual(len(questions()), 48)
        self.assertEqual(sum(y for _, y in questions()), 24)
        self.assertEqual(len({p for p, _ in questions()} | set(calibration())), 64)
        self.assertEqual(
            confusion({1, 2, 3, 4}, {1, 2}, {2, 3}),
            {"tp": 1, "fp": 1, "fn": 1, "tn": 1},
        )
        with self.assertRaises(ValueError):
            confusion({1}, {2}, {1})
