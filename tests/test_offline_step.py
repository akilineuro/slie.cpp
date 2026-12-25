import unittest
from importlib.util import find_spec

from slie_cpp.offline_step import sparse_step, validate


class StepTests(unittest.TestCase):
    def test_bounds(self):
        validate([([1, 2], 0)], 3, 2)
        for rows in (
            [],
            [([], 0)],
            [([0], False)],
            [([0], 3)],
            [([-1], 1)],
            [([1, 1, 1], 0)],
            [([1], 0), ([1], 2)],
        ):
            with self.assertRaises(ValueError):
                validate(rows, 3, 2)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_global_descent_and_ties(self):
        import numpy as np

        w = {k: np.ones((1, 3), dtype=np.float32) for k in ("b", "a")}
        g = {"b": np.array([[3.0, -4.0, 1.0]]), "a": np.array([[-3.0, 2.0, 3.0]])}
        step = sparse_step(w, g, 2, 0.5)
        self.assertEqual([(name, i) for name, i, _ in step], [("b", 1), ("a", 0)])
        np.testing.assert_allclose([v for _, _, v in step], [0.4, 0.3])

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_invalid_updates(self):
        import numpy as np

        w = {"a": np.ones((1, 2), dtype=np.float32)}
        for g in (
            {},
            {"a": np.ones((2, 1))},
            {"a": np.zeros((1, 2))},
            {"a": np.array([[0.0, np.nan]])},
        ):
            with self.assertRaises(ValueError):
                sparse_step(w, g, 2, 0.01)
        for budget, radius in [
            (0, 0.1),
            (1, 0),
            (True, 0.1),
            (1, float("inf")),
            (1, 1e-30),
        ]:
            with self.assertRaises(ValueError):
                sparse_step(w, w, budget, radius)
