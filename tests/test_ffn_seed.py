"""The new path must start silent and still expose a useful derivative."""
import unittest
from types import SimpleNamespace

from slie_cpp.ffn_growth import plan_growth
from test_ffn_growth import fixture

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "optional MLX backend")
class Seed(unittest.TestCase):
    def setUp(self):
        from slie_cpp.ffn_seed import initialize
        self.init = initialize
        model = fixture()
        self.plan = plan_growth(model, 2, 96)
        graph = model.computation_graph()
        self.net = SimpleNamespace(analysis=False, graph=graph, families=graph.candidates, w={})
        for edit in self.plan.extensions:
            rows = mx.concatenate((mx.ones((6, 4)), mx.zeros((2, 4))))
            self.net.w[edit.name] = rows if edit.axis else rows.T

    def test_first_gradient(self):
        for seed in (False, True):
            params, apply = self.init(self.net, self.plan, seed_inputs=seed)

            def loss(p):
                w = apply(p)
                x = mx.ones(4)
                gate = w["blk.0.ffn_gate.weight"] @ x
                up = w["blk.0.ffn_up.weight"] @ x
                return mx.sum(w["blk.0.ffn_down.weight"] @ (mx.sigmoid(gate)*gate*up))

            value, g = mx.value_and_grad(loss)(params)
            self.assertEqual(value.item(), loss({k:mx.zeros_like(v) for k,v in params.items()}).item())
            for e in self.plan.extensions:
                self.assertEqual(mx.any(g[e.name] != 0).item(), seed and e.axis == 0)

    def test_refusals(self):
        params, apply = self.init(self.net, self.plan, seed_inputs=True)
        name = self.plan.extensions[0].name
        with self.assertRaises(ValueError):
            apply({})
        with self.assertRaises(ValueError):
            apply({**params, name: mx.zeros((4, 4))})
        self.net.w[name] = mx.ones_like(self.net.w[name])
        with self.assertRaisesRegex(ValueError, "occupied"):
            self.init(self.net, self.plan, seed_inputs=True)
        self.net.analysis = True
        with self.assertRaisesRegex(ValueError, "editable"):
            self.init(self.net, self.plan, seed_inputs=True)
