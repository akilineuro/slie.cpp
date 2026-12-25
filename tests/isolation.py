"""Exercise automatic feature selection, subspace projection and edge cases."""

import unittest

import numpy as np
from slie_cpp.isolation import basis, remove_shared, shared_inputs


class Isolation(unittest.TestCase):
    def test_input_identity(self):
        for i in range(5):
            a = np.ones(5)
            b = np.ones(5)
            a[i] = 100
            b[i] = 40
            shared = shared_inputs(a, b)
            self.assertEqual(shared["frozen_columns"], [i])
            self.assertAlmostEqual(shared["guard_fraction"], 40 / 44)
            self.assertEqual(shared_inputs(a, b), shared_inputs(2 * a, b * 3))

    def test_no_overlap(self):
        self.assertEqual(shared_inputs([1, 0], [0, 1])["frozen_columns"], [])
        for a, b in [([1], [-1]), ([1], [1, 2]), ([float("nan")], [1])]:
            with self.assertRaises(ValueError):
                shared_inputs(a, b)

    def test_scan_masks_shared_columns(self):
        import mlx.core as mx
        from slie_cpp.internal_debug import rank

        class Probe:
            def __init__(self):
                self.candidates = {
                    "blk.5.attn_q.weight": mx.zeros((4, 4)),
                    "blk.2.ffn_up.weight": mx.zeros((4, 4)),
                }
                self.families = {
                    k: "attn" if ".attn_" in k else "ffn" for k in self.candidates
                }

            def logits(self, w, x):
                return mx.array([1.0, 0.0])

            def margin(self, w, row):
                return sum(
                    10 * v[:, 2].sum()
                    + (v[:, 1].sum() if row["repair"] else v[:, 3].sum())
                    for v in w.values()
                )

        diagnostics = {}
        masks, _ = rank(
            Probe(),
            [
                {"x": [1], "repair": True},
                {"x": [2], "repair": False, "guard": "isolate"},
            ],
            diagnostics,
        )
        for k, m in masks.items():
            self.assertEqual(diagnostics[k]["frozen_columns"], [2])
            self.assertTrue(all(m % 4 == 1))

    def test_project(self):
        rows = np.array([[1.0, 0.0, 1.0], [2.0, 0.0, 2.0]])
        q = basis(rows)
        self.assertEqual(len(q), 1)
        before = np.array([1.0, 4.0, 0.0])
        after = remove_shared(before, q)
        np.testing.assert_allclose(after, [0.5, 4.0, -0.5])
        np.testing.assert_allclose(rows @ after, 0, atol=1e-12)
        np.testing.assert_allclose(remove_shared(after, q), after)
        for m in [np.eye(3), np.zeros((2, 3)), np.array([[np.nan]])]:
            with self.assertRaises(ValueError):
                basis(m)


if __name__ == "__main__":
    unittest.main()
