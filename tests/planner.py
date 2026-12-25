"""Optional numerical regressions for profile-weighted update planning."""

import unittest

import numpy as np
from slie_cpp.planner import UpdatePlan, backtrack, unchanged_positions
from slie_cpp.profile import SensitivityProfile


class Planner(unittest.TestCase):
    def setUp(self):
        self.profile = SensitivityProfile("ab" * 32, {"p": (1, 2)})
        self.profile.add({"p": np.array([10.0, 1.0, 9.0])})

    def test_ancestor_filter(self):
        a = np.arange(6, dtype=np.float32).reshape(2, 3)
        b = a.copy()
        b[1, 0] = 0
        b[0, 0] = 1
        keep, report = unchanged_positions({"p": a}, {"p": b}, {"p": [3, 1, 4]})
        self.assertEqual(report["p"], {"proposed": 3, "excluded": 1})
        np.testing.assert_array_equal(keep["p"], [1, 4])
        self.assertEqual(b[1, 0], 0)

    def test_ancestor_filter_rejects_invalid_inputs(self):
        a = np.arange(6, dtype=np.float32).reshape(2, 3)
        b = a.copy()
        b[0, 0] = 1
        for mask in ([], [0], [2, 2], [1.0], [-1], [6], [True]):
            with self.assertRaises(ValueError):
                unchanged_positions({"p": a}, {"p": b}, {"p": mask})
        for invalid in (a.T, a.astype(float), a * np.nan):
            with self.assertRaises(ValueError):
                unchanged_positions({"p": invalid}, {"p": b}, {"p": [1]})

    def test_cheaper_coordinate_absorbs_more(self):
        plan = UpdatePlan(self.profile, {"p": [0, 1]})
        step = plan.step([[1.0, 1.0]], [1.0])
        np.testing.assert_allclose(step, [0.7, 0.3])
        self.assertLess(
            plan.describe(step)["estimated_risk"],
            plan.describe(np.array([0.5, 0.5]))["estimated_risk"],
        )
        np.testing.assert_allclose(
            UpdatePlan(self.profile, {"p": [1, 0]}).step([[1.0, 1.0]], [1.0]),
            step[::-1],
        )

    def test_bad_mask(self):
        for indices in ([], [-1], [2], [0, 0], [1.0], [[0]]):
            with self.assertRaises(ValueError):
                UpdatePlan(self.profile, {"p": indices})
        with self.assertRaises(ValueError):
            UpdatePlan(self.profile, {"p": [0]}).step([[1.0, 1.0]], [1.0])

    def test_invalid_system(self):
        plan = UpdatePlan(self.profile, {"p": [0, 1]})
        for jac, rhs in (([[np.nan, 1]], [0]), ([[0, 1]], [[1]]), ([[0, 1]], [np.inf])):
            with self.assertRaises(ValueError):
                plan.step(jac, rhs)

    def test_no_signal(self):
        profile = SensitivityProfile("cd" * 32, {"p": (1, 2)})
        profile.add({"p": np.zeros(3)})
        with self.assertRaises(ValueError):
            UpdatePlan(profile, {"p": [0, 1]})

    def test_backtracking(self):
        self.assertEqual(
            backtrack(0.0, 4.0, 1.0, lambda x: (x - 1.0) ** 2), (1.0, 0.25)
        )
        for cost in (float("nan"), 1.0, 2.0):
            self.assertEqual(
                backtrack(0.0, 4.0, 1.0, lambda x, cost=cost: cost), (0.0, 0.0)
            )


if __name__ == "__main__":
    unittest.main()
