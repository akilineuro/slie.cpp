import importlib.util
import unittest
from types import SimpleNamespace

from slie_cpp.suffix_protection import dependent_guards, propose


def fixture():
    return [
        {"x": [1], "response_length": 2, "target": 1, "repair": True},
        {"x": [1, 1], "target": 0, "repair": False, "guard": "confidence"},
        {"x": [3], "target": 0, "repair": False, "guard": "profile"},
    ]


class Roles(unittest.TestCase):
    def test_only_after_a_miss_in_the_same_response(self):
        rows = fixture()
        self.assertEqual(dependent_guards(rows), {1})
        rows[0]["repair"] = False
        self.assertFalse(dependent_guards(rows))
        rows = fixture()
        rows[1]["guard"] = "profile"
        self.assertFalse(dependent_guards(rows))
        del rows[0]["response_length"]
        self.assertFalse(dependent_guards(rows))

    def test_unbound_suffix(self):
        for change in ({"response_length": 2}, {"x": [1, 0]}):
            rows = fixture()
            rows[1].update(change)
            with self.assertRaises(ValueError):
                dependent_guards(rows)


@unittest.skipUnless(
    importlib.util.find_spec("mlx") and importlib.util.find_spec("numpy"),
    "requires MLX",
)
class Numerical(unittest.TestCase):
    def test_preserve_decision_while_changing_prefix(self):
        import mlx.core as mx
        import numpy as np
        from slie_cpp.shared_projection import proposals

        mx.set_default_device(mx.cpu)

        class Net:
            analysis = True
            graph = SimpleNamespace(
                nodes=[SimpleNamespace(family="attn", tensors=("k",), inputs=("in",))]
            )

            def __init__(self):
                self.w = self.candidates = {"k": mx.zeros((2, 4))}

            def logits(self, changes, prompt, observe=None):
                x = mx.eye(4)[
                    mx.array([3] if prompt == [3] else list(range(len(prompt))))
                ]
                if observe:
                    observe(SimpleNamespace(name="in"), x[None])
                return changes.get("k", self.w["k"]) @ mx.sum(x, axis=0) + mx.array(
                    [1.0, 0.0]
                )

        net = Net()
        with self.assertRaises(ArithmeticError):
            proposals(net, "k", [([1], 1, ())], [[1, 1], [3]])
        step, info = propose(net, "k", fixture(), lead=2.0)
        self.assertEqual(info["dependent_guards"], 1)
        self.assertEqual(info["constraints"], 3)
        edited = {"k": mx.array(step)}
        opening = net.logits(edited, [1])
        self.assertAlmostEqual(float(opening[1] - opening[0]), 2.0, places=5)
        for prompt in ([1, 1], [3]):
            np.testing.assert_allclose(
                np.asarray(net.logits(edited, prompt)),
                np.asarray(net.logits({}, prompt)),
                atol=1e-6,
            )
        with self.assertRaisesRegex(ArithmeticError, "independent"):
            propose(net, "k", fixture()[:2], lead=2.0)


class Native(unittest.TestCase):
    def test_confidence_veto_even_when_parent_opening_failed(self):
        from unittest.mock import patch

        from slie_cpp.shared_checks import preview

        seq = [([1], [2, 3]), ([4], [2, 3])]
        old = [{"ids": (7, 3), "stopped": True}] * 2
        new = [{"ids": (2, 3), "stopped": True}] * 2
        baseline = [[(2, 7, 1.0), (3, 3, 0.1)]] * 2
        candidate = [[(2, 2, 0.1), (3, 3, 0.15)], [(2, 2, 0.1), (3, 3, 0.01)]]
        with (
            patch("slie_cpp.shared_checks.greedy_lines", side_effect=[old, old, new]),
            patch(
                "slie_cpp.shared_checks.scores",
                side_effect=[baseline] * 4 + [candidate] * 2,
            ),
        ):
            result = preview(
                None,
                None,
                "blk.1.attn_v.weight",
                (1.0,),
                seq,
                4,
                lambda: None,
                suffixes={((1, 2), 3)},
            )
        self.assertEqual(result["correct"], 2)
        self.assertFalse(result["passed"])
        for mode in ("serial", "batched"):
            self.assertAlmostEqual(
                result["suffix_checks"][mode]["mean_nll_increase"], 0.05
            )
        with self.assertRaisesRegex(PermissionError, "unbound suffix"):
            preview(
                None,
                None,
                "blk.1.attn_v.weight",
                (1.0,),
                seq,
                4,
                lambda: None,
                suffixes={((1, 2), 7)},
            )
