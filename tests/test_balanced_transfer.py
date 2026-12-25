import math
import unittest
from importlib.util import find_spec

from slie_cpp.balanced_transfer import margins, solve


class BalancedTests(unittest.TestCase):
    def test_label_invariance(self):
        values = [[5, 3, 100], [3, 4, 100]] * 2
        self.assertEqual(margins(values, [0, 1]), [2.0, 1.0] * 2)
        shifted = [[a + 7, b + 7, c] for a, b, c in values]
        self.assertEqual(margins(values, [0, 1]), margins(shifted, [0, 1]))
        with self.assertRaises(ValueError):
            margins(values, [1, 1])
        with self.assertRaises(ArithmeticError):
            margins([[float("nan"), 0]] * 4, [0, 1])

    def test_constant_label_is_insufficient(self):
        for logits in ([1, 0], [0, 1], [1, 1]):
            self.assertLessEqual(min(margins([logits] * 4, [0, 1])), 0)


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class SolverTests(unittest.TestCase):
    def test_analytic_worst_case(self):
        # max min(x,2y) with x^2+4y^2<=1, plus an unused projection
        a = [[1, 0, 0], [0, 2, 0]] * 4
        x, lower, upper = solve(a, [1, 4, 0])
        self.assertAlmostEqual(lower, 1 / math.sqrt(2))
        self.assertAlmostEqual(lower, upper)
        self.assertAlmostEqual(x[0], 2 * x[1])
        self.assertEqual(x[2], 0)
        self.assertAlmostEqual(x[0] ** 2 + 4 * x[1] ** 2, 1)

    def test_order_independence(self):
        rows = [[1, -0.5], [-0.5, 2]] * 4
        a, lo, hi = solve(rows, [1, 1])
        b, *_ = solve(rows[::-1], [1, 1])
        self.assertLess(hi - lo, 1e-4)
        self.assertLess(max(abs(a - b)), 1e-6)
        self.assertAlmostEqual(lo, min(a[0] - 0.5 * a[1], 2 * a[1] - 0.5 * a[0]))
        self.assertGreater(lo, 0.5 / math.sqrt(2))

    def test_no_direction(self):
        for rows, e in [
            ([[1], [-1]] * 4, [1]),
            ([[1]] * 8, [0]),
            ([[0]] * 8, [1]),
            ([[float("nan")]] * 8, [1]),
            ([[1]] * 7, [1]),
        ]:
            with self.assertRaises(ValueError):
                solve(rows, e)
