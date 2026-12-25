import unittest
from types import SimpleNamespace

from slie_cpp.acquisition import eligible_projections

try:
    import mlx.core as mx
    import numpy as np
except ImportError:
    mx = None


class Budget(unittest.TestCase):
    def test_graph_and_worker_limits(self):
        layout = SimpleNamespace(
            architecture="qwen2",
            tensors={
                k: SimpleNamespace(shape=(2, v))
                for k, v in {"fit": 2, "big": 16000001, "other": 1}.items()
            },
            computation_graph=lambda: SimpleNamespace(candidates=["fit", "big"]),
        )
        self.assertEqual(eligible_projections(layout, 4), {"fit": 4})
        self.assertEqual(eligible_projections(layout, 100000000), {"fit": 4})
        self.assertFalse(eligible_projections(layout, 3))
        with self.assertRaises(ValueError):
            eligible_projections(layout, True)
        layout.architecture = "llama"
        self.assertFalse(eligible_projections(layout, 4))


@unittest.skipIf(mx is None, "needs MLX")
class Common(unittest.TestCase):
    def test_joint_response(self):
        from slie_cpp.common_direction import direction

        x = np.array([[1.0, 0.0], [0.0, 2.0]])
        u = direction(x)
        self.assertTrue(np.all(x @ u > 0))
        self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, places=6)
        np.testing.assert_array_equal(x, [[1, 0], [0, 2]])
        self.assertIsNone(direction([[1], [-1]]))
        self.assertIsNone(direction([[1], [0]]))
        with self.assertRaises(ValueError):
            direction([[np.inf]])

    def test_reject_answer_in_prompt(self):
        from slie_cpp.common_direction import diagnose

        with self.assertRaisesRegex(ValueError, "answer tokens"):
            diagnose(None, ["key"], [[i] for i in range(8)], [7, 8])

    def test_alternate_prompts_only_score(self):
        from unittest.mock import patch

        from slie_cpp.common_direction import diagnose

        def row(value):
            return {"k": (np.ones((1, 1)), np.array([[value]]))}

        with patch(
            "slie_cpp.common_direction.projection_rows",
            return_value=[row(1)] * 8 + [row(-1)] * 8,
        ):
            result = diagnose(None, ["k"], [], [])
        self.assertEqual(result, {"scores": {"k": -1.0}, "ranked": []})
