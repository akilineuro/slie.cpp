"""Regression checks for matched precision experiments."""
import unittest

from experiments.alignment_probe import samples
from experiments.alignment_review import check_fit


class AlignmentTrial(unittest.TestCase):
    def test_literal_answers_and_repeatability(self):
        cases = list(samples())
        self.assertEqual(cases, list(samples()))
        for prompt,answer in cases:
            literal = prompt.split("'")[1]
            self.assertEqual(len(literal.encode("ascii")), int(answer))

    def test_must_actually_adjust_same_start(self):
        first = dict(step=0, margins=[-1,0], eligible=False,
                     protection=dict(profile=dict(passed=False)))
        def aligned(lift, **changes):
            return {**first, "native_alignment": dict(conflicts=1, extra_log_odds=lift), **changes}
        check_fit([first], [aligned(0.1)])
        for changed in (aligned(0.0), aligned(float("nan")), aligned(0.1, margins=[1,0])):
            with self.assertRaises(ValueError):
                check_fit([first], [changed])
        with self.assertRaises(ValueError):
            check_fit([first], [aligned(0.1), dict(first, step=1, eligible=True)])
