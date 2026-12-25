import math
import unittest

from slie_cpp.transfer_probe import compare, partners, probe


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.training = [([i], [i % 2]) for i in range(4)]
        self.baseline = [(1.0, True)] * 5

    def test_roles(self):
        self.assertEqual(
            partners(self.training), [(0, 2, 3), (1, 3, 2), (2, 0, 1), (3, 1, 0)]
        )
        for invalid in [
            self.training[:3],
            self.training[:2] * 2,
            self.training[:2] + self.training[3:] + self.training[2:3],
        ]:
            with self.assertRaises(ValueError):
                partners(invalid)

    def test_non_compensation(self):
        after = [(0.1, True)] * 5
        self.assertTrue(compare(self.baseline, after, (0, 2, 3))["passed"])
        for i, change in [
            (0, (1.0, True)),
            (2, (1.0, True)),
            (3, (1.01, True)),
            (4, (0.1, False)),
        ]:
            rows = after.copy()
            rows[i] = change
            self.assertFalse(compare(self.baseline, rows, (0, 2, 3))["passed"])
        with self.assertRaises(ValueError):
            compare(self.baseline, after[:-1] + [(math.nan, True)], (0, 2, 3))

    def test_contrast(self):
        from slie_cpp.transfer_probe import preference_change

        for gaps in ([0, 0, 1, -0.1], [0, 0, 0, 0], [0, 0, -0.1, 1]):
            self.assertFalse(
                preference_change([0] * 4, gaps, (0, 2, 3))["both_improved"]
            )
        self.assertTrue(
            preference_change([0] * 4, [0, 0, 0.1, 0.2], (0, 2, 3))["both_improved"]
        )

    def test_finite_step(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("requires MLX")

        class Linear:
            def __init__(self, sign):
                self.candidates = {"w": mx.zeros((2,))}
                self.sign = sign

            def logits(self, w, x):
                return (
                    w.get("w", self.candidates["w"])
                    * [1.0, self.sign, 1.0, self.sign, 0.0][x[0]]
                )

        for sign in (-1.0, 1.0):
            net = Linear(sign)
            report = probe(net, self.training, [([4], [0])], 0.25, contrasts=True)
            self.assertEqual(report["passed"], sign < 0)
            for row in report["trials"]:
                self.assertEqual(row["contrast"]["both_improved"], sign < 0)
                self.assertAlmostEqual(
                    row["partner_gain"],
                    math.log(2) - math.log1p(math.exp(-0.5)),
                    places=5,
                )
            self.assertEqual(net.candidates["w"].tolist(), [0.0, 0.0])
