"""Compare the production decoder's two ranking paths on tiny dense layouts."""
import unittest

try:
    import mlx.core as mx
    import numpy as np
except ImportError:
    mx = None


def decoder(architecture):
    from test_graph import shapes
    from slie_cpp.graph import dense_graph
    from slie_cpp.internal_debug import Decoder

    rng = np.random.default_rng(1234)
    data = shapes()
    if architecture == "llama":
        data = {k: v for k, v in data.items() if not k.endswith(".bias")}
        data["output.weight"] = (4, 11)
    net = Decoder.__new__(Decoder)
    net.analysis = True
    net.graph = dense_graph(architecture, data, 1, 4, 6, 2, 1, 11)
    net.context, net.width, net.eps, net.base = 16, 2, 1e-5, 10000.
    net.w = {k: mx.array(rng.normal(size=v[::-1]).astype("f") * 0.5)
             for k, v in data.items()}
    net.families = net.graph.candidates
    net.candidates = {k: net.w[k] for k in net.families}
    return net


@unittest.skipIf(mx is None, "requires MLX")
class Ranking(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(x=[2, 5], target=6, repair=True),
            dict(x=[1, 3, 5], target=4, repair=True),
            dict(x=[7, 4, 1, 3], target=3, repair=False, guard="confidence"),
            dict(x=[4, 8], target=5, repair=False, guard="profile"),
        ]

    def test_parity(self):
        from slie_cpp.internal_debug import rank
        with mx.stream(mx.cpu):
            for arch in ("qwen2", "llama"):
                net = decoder(arch)
                for groups in (None, [[0, 1]]):
                    reference = [dict(r) for r in self.rows]
                    masks, scores = rank(net, reference, budget=3, selection_groups=groups)
                    for limit in (440, 4096):
                        with self.subTest(arch=arch, groups=groups, limit=limit):
                            rows = [dict(r) for r in self.rows]
                            selected, result = rank(net, rows, budget=3, factor_bytes=limit,
                                                    selection_groups=groups)
                            self.assertEqual(rows, reference)
                            self.assertEqual(selected.keys(), masks.keys())
                            self.assertEqual(result.keys(), scores.keys())
                            for k in selected:
                                np.testing.assert_array_equal(selected[k], masks[k])
                            for k in scores:
                                np.testing.assert_allclose(result[k], scores[k], rtol=1e-5, atol=1e-10)

    def test_budget_and_roles(self):
        from slie_cpp.factored_rank import partitions
        from slie_cpp.internal_debug import rank
        net = decoder("qwen2")
        self.assertEqual(len(partitions(net.candidates, 11, 440)), 7)
        self.assertEqual(len(partitions(net.candidates, 11, 4096)), 1)
        for bad in (True, 0, 439, 440.0):
            with self.assertRaisesRegex(ValueError, "factor"):
                rank(net, self.rows, budget=3, factor_bytes=bad)
        self.rows[-1]["guard"] = "isolate"
        with self.assertRaisesRegex(ValueError, "unsupported margin"):
            rank(net, self.rows, budget=3, factor_bytes=4096)
