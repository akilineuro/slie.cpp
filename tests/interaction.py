"""Analytic interaction checks independent of training data or model shape."""

import unittest

import mlx.core as mx
import numpy as np
from slie_cpp.interaction import conflicts, constraints
from slie_cpp.internal_debug import projected_step


class Interaction(unittest.TestCase):
    def test_only_harmful_joint_drift(self):
        mixed, flags = conflicts(
            [1] * 4, [1.2, 0.9, 1.2, 1.2], [1.2, 0.9, 1.2, 1.2], [0.8, 0.8, 1.3, 1.6]
        )
        np.testing.assert_allclose(mixed, [-0.6, 0, -0.1, 0.2], atol=1e-12)
        self.assertEqual(flags.tolist(), [True, False, False, False])
        with self.assertRaises(ValueError):
            conflicts([1], [2], [3], [np.nan])

    def test_correction(self):
        # The two projections are individually harmless. Together they cost 0.5.
        class Network:
            def margin(self, w, row):
                a = w.get("a", mx.zeros(1))[0]
                b = w.get("b", mx.zeros(1))[0]
                return 1 + a + b - 10 * a * b

        current = {"a": mx.array([0.5]), "b": mx.array([0.25])}
        ids = {k: mx.array([0]) for k in current}
        rows = [{"repair": True}, {"repair": False}]
        matrix, rhs, report = constraints(
            Network(),
            rows,
            ids,
            current,
            np.array([0.0, 1.0]),
            np.array([1.0, 0.5]),
            [[1.0, 1.0], [-1.5, -4.0]],
        )
        self.assertEqual(report["harmful"], [1])
        np.testing.assert_allclose(matrix, [[-2.5, -5.0]])
        np.testing.assert_allclose(rhs, [1.25])
        step = projected_step(matrix, rhs)
        updated = {
            k: w + float(delta)
            for (k, w), delta in zip(current.items(), step, strict=True)
        }
        self.assertGreater(Network().margin(updated, rows[1]).item(), 1.0)


if __name__ == "__main__":
    unittest.main()
