import math
import unittest

from slie_cpp.answer_pairs import bind_pairs, log_gap


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.pair = {"x": [0], "chosen": [1, 0], "other": [0, 1]}
        self.rows = [
            {"x": [0], "target": 1, "repair": True},
            {"x": [1], "target": 0, "repair": False},
        ]

    def test_binding(self):
        self.assertEqual(bind_pairs(self.rows, None, 2, 3), [])
        self.assertEqual(bind_pairs(self.rows, [self.pair], 2, 3), [self.pair])
        for change in (
            {"x": [1]},
            {"chosen": [0, 0]},
            {"other": [1, 1]},
            {"other": [0]},
            {"other": [False, 0]},
            {"other": [0, 2]},
        ):
            with self.assertRaises(ValueError):
                bind_pairs(self.rows, [self.pair | change], 2, 3)
        for pairs in ([], [self.pair] * 2, [self.pair]):
            with self.assertRaises(ValueError):
                bind_pairs(self.rows, pairs, 2, 2)

    def test_gradient(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("requires MLX")

        def logits(w, x):
            return mx.stack([w * sum(x), w])

        def exact(w):
            return w - math.log(2) - w + math.log1p(math.exp(w))

        value, grad = mx.value_and_grad(lambda w: log_gap(logits, w, self.pair))(
            mx.array(0.4)
        )
        self.assertAlmostEqual(float(value.item()), exact(0.4), places=6)
        self.assertAlmostEqual(
            float(grad.item()), (exact(0.4001) - exact(0.3999)) / 0.0002, places=5
        )
        reverse = self.pair | {"chosen": [0, 1], "other": [1, 0]}
        self.assertAlmostEqual(
            float(log_gap(logits, mx.array(0.4), reverse).item()), -exact(0.4), places=6
        )


class TransferTests(unittest.TestCase):
    def test_constant_and_single_template_shortcuts(self):
        from experiments.answer_trial import breakdown

        for period in (2, 16):
            rows = [(False, i % period < period // 2) for i in range(16)]
            results = {mode: {"held_out": rows} for mode in ("plain", "catalog")}
            for tasks in breakdown(results).values():
                for report in tasks.values():
                    self.assertFalse(report["balanced"])

    def test_disjoint_prompts(self):
        from experiments.answer_trial import tasks

        examples = tasks(["a", "b", "c", "d"])
        self.assertEqual(len({p for p, _ in examples}), 8)
        self.assertEqual(len({k for _, k in examples}), 4)
        self.assertEqual(
            [k for _, k in examples], [k for _, k in tasks(["e", "f", "g", "h"], True)]
        )
