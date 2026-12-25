import unittest

from slie_cpp.regression_repair import repair_step, select_rollback

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "training environment required")
class Dependencies(unittest.TestCase):
    def test_conflict_veto_and_discount(self):
        delta = np.ones(4)
        grad = np.array([-8.0, -6.0, -5.0, 1.0])
        self.assertEqual(select_rollback(delta, grad, 4, 1).tolist(), [0])
        risk = np.array([9.0, 5.0, 0.5, 0.0])
        self.assertEqual(select_rollback(delta, grad, 4, 1, risk=risk).tolist(), [2])
        self.assertEqual(select_rollback(delta, grad, 9, 4, risk=risk).tolist(), [2, 1])

    def test_bad_map(self):
        for risk in (np.array([-1.0]), np.array([np.nan]), np.zeros(2)):
            with self.assertRaises(ValueError):
                select_rollback(np.ones(1), -np.ones(1), 3, 1, risk=risk)

    def test_block_restriction_keeps_coordinate_alignment(self):
        values = {"a": np.ones(2), "b": np.ones(2)}
        risk = {"b": np.array([2.0, 0.0]), "a": np.zeros(2)}
        updated = repair_step(
            values,
            [0],
            [1],
            lambda i: {k: -v for k, v in values.items()},
            {"a": 8, "b": 2},
            [2],
            risks=risk,
        )
        self.assertEqual(updated["b"].tolist(), [1, 0])
        self.assertEqual(updated["a"].tolist(), [1, 1])
        self.assertEqual(values["b"].tolist(), [1, 1])
