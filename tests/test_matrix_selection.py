import unittest
from importlib.util import find_spec

from slie_cpp.matrix_selection import alignment, choose


def evidence(score):
    return [(score, 0)] * 4


class MatrixSelection(unittest.TestCase):
    def test_budget_is_global(self):
        costs = {"big": 6, "left": 5, "right": 5}
        rows = {k: evidence(s) for k, s in zip(costs, (11, 9, 9), strict=True)}
        result = choose(costs, rows, 10)
        self.assertEqual(result["keys"], ("left", "right"))
        self.assertEqual(result["parameters"], 10)

    def test_guard_and_worst_direction(self):
        rows = {"a": evidence(100)[:3] + [(8, 9)], "b": evidence(1)}
        self.assertEqual(choose({"a": 1, "b": 1}, rows, 2)["keys"], ("b",))

    def test_tie_break(self):
        costs = {"z": 2, "b": 1, "a": 1}
        rows = {k: evidence(1) for k in costs}
        self.assertEqual(choose(costs, rows, 1)["keys"], ("a",))

    def test_reject_invalid_or_ineligible(self):
        for rows in ({}, {"a": evidence(float("nan"))}, {"a": []}, {"a": evidence(0)}):
            with self.assertRaises(ValueError):
                choose({"a": 1}, rows, 2)
        with self.assertRaises(ValueError):
            choose({"a": 3}, {"a": evidence(1)}, 2)

    @unittest.skipUnless(find_spec("numpy"), "requires offline training environment")
    def test_sign_prediction(self):
        self.assertEqual(alignment([-5, 2], [-2, 3], [4, 1]), (5, 3))
        with self.assertRaises(ValueError):
            alignment([1], [2], [float("inf")])
