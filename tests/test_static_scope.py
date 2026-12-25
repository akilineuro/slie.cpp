import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class StaticScopeTests(unittest.TestCase):
    def test_constraints(self):
        import numpy as np

        from experiments.static_scope import direction

        a = np.array([1.0, 2.0, 3.0])
        g = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        key = direction(a, g)
        np.testing.assert_allclose(g @ key, 0, atol=1e-8)
        self.assertAlmostEqual(a @ key, 1)
        for invalid in [g[0], np.zeros(3), [1, 2, float("nan")]]:
            with self.assertRaises(ValueError):
                direction(invalid, g)

    def test_strict(self):
        from experiments.static_scope import decide

        def check(a, b):
            return decide(
                [
                    {"role": "transfer", "response": a},
                    {"role": "control", "response": b},
                ]
            )["passed"]

        self.assertTrue(check(1, 0.5))
        self.assertFalse(check(1, -1))
        self.assertFalse(check(-1, 0.1))
        with self.assertRaises(ValueError):
            check(1, float("nan"))
