import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("mlx") and importlib.util.find_spec("numpy"),
    "requires MLX",
)
class Correction(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from slie_cpp.projection_correction import corrected_proposal

        mx.set_default_device(mx.cpu)
        self.solve = corrected_proposal

        class Net:
            analysis = True
            graph = SimpleNamespace(
                nodes=[
                    SimpleNamespace(
                        family="projection", tensors=("k",), inputs=("source",)
                    )
                ]
            )

            def __init__(self):
                self.candidates = self.w = {"k": mx.zeros((1, 2))}

            def logits(self, changes, prompt, observe=None):
                x = mx.array([[[1.0, 0.0] if prompt == [1] else [0.0, 1.0]]])
                if observe:
                    observe(SimpleNamespace(name="source"), x)
                value = changes.get("k", self.w["k"]) @ x[0, 0]
                return mx.concatenate(
                    [mx.zeros((1,)), value - 0.08 * value * value - 1.5]
                )

        self.net = Net()

    def run_case(self):
        return self.solve(self.net, "k", [([1], 1, ())], [[2]], lead=2.0)

    def test_curvature_and_protection(self):
        delta, status = self.run_case()
        self.assertEqual(status, "corrected")
        self.assertGreater(float(delta[0, 0]), 3.5)
        self.assertEqual(delta[0, 1], 0.0)
        self.assertEqual(self.net.w["k"].tolist(), [[0.0, 0.0]])
        self.assertIs(self.net.w, self.net.candidates)

    def test_bounded_fallback(self):
        import numpy as np

        first = np.array([[3.5, 0]], dtype="f")
        for change, status in (
            ([4, 0], "radius"),
            ([1, 0.1], "guard"),
            ([-1, 0], "regression"),
        ):
            with patch(
                "slie_cpp.projection_correction.proposals",
                side_effect=[(first, {}), (np.array([change], dtype="f"), {})],
            ) as solver:
                result, why = self.run_case()
                self.assertEqual(why, status)
                self.assertIs(result, first)
                self.assertEqual(solver.call_count, 2)
