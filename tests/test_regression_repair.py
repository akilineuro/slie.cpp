import unittest

from slie_cpp.regression_repair import (
    attribution,
    regressions,
    repair_step,
    select_rollback,
)

try:
    import numpy as np
except ImportError:
    np = None


class RepairTests(unittest.TestCase):
    def test_scan(self):
        a = {"task": "a", "ids": [4, 5], "ok": True}
        b = {"task": "a", "ids": [4, 9], "ok": False}
        grade = lambda r: r["ok"]
        found = list(regressions([a, b, a, b], [b, a, a, b], grade))
        self.assertEqual(len(found), 1)
        i, case = found[0]
        self.assertEqual(
            (i, case["prefix"], case["target"], case["wrong"]), (0, [4], 5, 9)
        )
        for change in ({"ids": [4]}, {"ids": [4, 5]}, {"task": "b"}):
            with self.assertRaises(ValueError):
                list(regressions([a], [{**b, **change}], grade))
        with self.assertRaises(ValueError):
            list(regressions([a], [], grade))

    def test_interventions(self):
        def row(m, ok=False):
            return {"margin": m, "pass": ok}

        before = [row(-1), row(-2), row(-3)]
        omissions = {
            52: [row(8), row(2, True), row(None)],
            6: [row(1, True), row(4, True), row(-4)],
        }
        self.assertEqual(attribution(before, omissions), [6, 6, None])
        with self.assertRaises(ValueError):
            attribution(before, {52: []})

    @unittest.skipIf(np is None, "NumPy required")
    def test_bounded_positive_impact(self):
        a = np.array([-1.0, 2.0, 0.0, -4.0])
        g = np.ones_like(a)
        self.assertEqual(select_rollback(a, g, 10, 1).tolist(), [3])
        self.assertEqual(select_rollback(a, g, 10, 4).tolist(), [3, 0])
        self.assertEqual(select_rollback(a, g, 2, 4).tolist(), [3])
        self.assertEqual(select_rollback(g, g, 2, 4).tolist(), [])
        with self.assertRaises(ValueError):
            select_rollback(a, g * np.nan, 1, 2)

    @unittest.skipIf(np is None, "NumPy required")
    def test_union_restrictions_and_immutability(self):
        values = {
            "q": np.array([[-2.0, -1.0]], np.float32),
            "v": np.array([[-5.0]], np.float32),
        }

        def grad(i):
            self.assertNotEqual(i, 2)
            return {k: np.ones_like(v) for k, v in values.items()}

        result = repair_step(
            values, [0, 0, 4], [3, 3, 3], grad, {"q": 55, "v": 33}, [55, 55, None]
        )
        self.assertEqual(result["q"].tolist(), [[0.0, -1.0]])
        self.assertEqual(result["v"].tolist(), [[-5.0]])
        self.assertEqual(values["q"].tolist(), [[-2.0, -1.0]])
